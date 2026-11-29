"""Analytic metric room with independently rendered colour and axial depth."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from havln_agent.perception import Camera
from havln_agent.rgbd_map.display import decode, render
from havln_agent.rgbd_map.grid import RollingGrid, body_pose, changed_foreground
from havln_agent.rgbd_map.memory import SpatialMemory, observation_summary
from havln_agent.rgbd_map.odometry import RGBDFrame

CFG = yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/agent.yaml').read_text())['spatial_map']
CAM = Camera(192,160,82,0,10,True,1.25,1.5,.10,.25,15)
TEXTURE = np.random.RandomState(42).randint(15,240,(192,192,3)).astype('uint8')


def pose(x=0.,z=0.,yaw=0.,pitch=0.):
    a,b = np.radians([yaw,pitch])
    Y = np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    P = np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
    M = np.eye(4)
    M[:3,:3],M[:3,3] = Y@P,(x,0,z)
    return M


def room(M):
    v,u=np.indices((CAM.height,CAM.width))
    f=CAM.width/(2*np.tan(np.radians(CAM.hfov/2)))
    rays=np.stack(((u-(CAM.width-1)/2)/f,(v-(CAM.height-1)/2)/f,np.ones_like(u)),axis=-1)@M[:3,:3].T
    depth=np.full(u.shape,np.inf)
    rgb=np.zeros((*u.shape,3),np.uint8)
    for idx,(axis,value) in enumerate(((0,-1.5),(0,1.7),(1,CAM.camera_height),(1,-1.3),(2,3.1),(2,-3.2))):
        with np.errstate(divide='ignore'):
            d=(value-M[axis,3])/rays[...,axis]
        use=(d>0)&(d<depth)
        p=M[:3,3]+rays[use]*d[use,None]
        a,b=(np.delete(p,axis,axis=1)*16).astype(int).T
        rgb[use]=TEXTURE[(a+idx*27)%192,b%192]
        depth[use]=d[use]
    return rgb,(depth/10).astype('float32')


class GeometryTests(unittest.TestCase):
    def test_metric_backprojection_pitch_and_yaw(self):
        for M in (pose(),pose(yaw=22),pose(pitch=-25),pose(pitch=17,yaw=15)):
            rgb,depth=room(M)
            frame=RGBDFrame(rgb,depth,CAM,.2,5.,0)
            px=frame.points[-5,CAM.width//2]
            world=M[:3,:3]@px+M[:3,3]
            self.assertAlmostEqual(px[2],10*depth[-5,CAM.width//2],places=5)
            self.assertLess(min(abs(world[1]-CAM.camera_height),abs(world[2]-3.1)),1e-4)
            np.testing.assert_allclose(body_pose(M,CAM)[0],[0,0],atol=1e-6)

    def test_independent_heights_ignore_occlusion_and_roll_together(self):
        from havln_agent.rgbd_map.odometry import DepthFrame
        g = RollingGrid(10,.05,3,height_bands=True)
        cam = CAM
        heights = np.array([.35, .95])
        points = np.column_stack(([.02,.02],cam.camera_height-heights,[2.02,2.02]))
        x,z = g.indices(points[:,[0,2]]).T
        upper = np.full_like(g.ground, -np.inf)
        held = np.zeros_like(g.visited)
        empty = DepthFrame(np.zeros((cam.height,cam.width)),cam,.2,5.)
        def update(frame, mask):
            return g.bands.update(g,frame,pose(),cam,points[mask],z[mask],x[mask],heights[mask],upper,held,None)
        update(empty,[0,1])
        update(empty,[0,1])
        iz,ix = z[0],x[0]
        self.assertEqual(sum(g.bands.votes[iz,ix]>=16),2)
        depth = empty.depth.copy()
        u,v,_ = empty.pixels(points)
        depth[v[1]-2:v[1]+3,u[1]-2:u[1]+3] = .35  # A measured 3.5m return behind the upper endpoint.
        see_through = DepthFrame(depth,cam,.2,5.)
        update(see_through,[])
        self.assertEqual(sum(g.bands.votes[iz,ix]>=16),2)
        update(see_through,[])
        self.assertEqual(sum(g.bands.votes[iz,ix]>=16),1)
        self.assertTrue(g.bands.votes[iz,ix,0])
        g.roll([2.1,1.])
        ix,iz = g.indices(points[0,[0,2]])
        self.assertTrue(g.bands.votes[iz,ix,0])
        np.testing.assert_allclose(g.bands.points[iz,ix,0],points[0])
        g.roll([30,30])
        self.assertFalse(g.bands.votes.any() or g.bands.missed.any())

    def test_new_floor_requires_corroboration(self):
        g = RollingGrid(10,.05,3,height_bands=True)
        g.confidence[5,5] = 20
        sample = np.full_like(g.ground,np.inf)
        sample[5,5] = -.18
        self.assertFalse(g.bands.confirmed_floor(g.ground,g.confidence,sample)[5,5])
        self.assertEqual(g.ground[5,5],0.)
        self.assertEqual(g.confidence[5,5],1)
        self.assertTrue(g.bands.confirmed_floor(g.ground,g.confidence,sample)[5,5])

    def test_only_historical_extent_can_narrow_a_contact_and_never_certify_free(self):
        g = RollingGrid(10,.05,3,height_bands=True)
        g.current_hits = np.zeros_like(g.visited)
        ix,iz = g.indices([.13,.27])
        g.bands.votes[iz,ix,0] = 19
        g.bands.bounds[iz,ix,0] = [.147,.29,.148,.291]
        labels = np.ones_like(g.hits)
        labels[iz,ix] = 2
        center,heading = np.array([.015,0.]),np.array([0.,1.])
        def query():
            return g.corridor(labels,center,heading,.1,.5,edges=np.zeros_like(g.visited))
        historical = query()
        self.assertEqual(historical['step_state'],'UNKNOWN')
        g.current_hits[iz,ix] = True
        self.assertEqual(query()['step_state'],'BLOCKED')

    def test_passive_segment_requires_level_and_never_bridges_a_gap(self):
        from havln_agent.rgbd_map.submap import PassiveSubmap
        from havln_agent.replay_server import EpisodeReplay
        sub = PassiveSubmap(CFG)
        frames = [RGBDFrame(*room(pose(z=.1*i)),CAM,.2,5,i) for i in range(6)]
        for f in frames:
            f.floor_pitch = f.floor_distance = None
        relative = pose(z=-.1)
        first = sub.update(frames[0],frames[1],relative,CAM,1.)
        self.assertNotIn("raster",first)
        frames[2].floor_pitch, frames[2].floor_distance = 0., CAM.camera_height+.15
        self.assertNotIn("raster",sub.update(frames[1],frames[2],relative,CAM,2.))
        frames[3].floor_pitch, frames[3].floor_distance = 0., CAM.camera_height+.15
        known = sub.update(frames[2],frames[3],relative,CAM,3.)
        self.assertTrue(known["checkpoint"])
        later = sub.update(frames[3],frames[4],relative,CAM,4.)
        replay = EpisodeReplay.__new__(EpisodeReplay)
        replay.spatial = {"obs_000003":{"local_submap":known},"obs_000004":{"local_submap":later}}
        before = replay._bev_labels('obs_000003',local=True).copy()
        np.testing.assert_array_equal(replay._bev_labels('obs_000004',local=True),sub.raster)
        self.assertTrue(replay.frame('obs_000003','bev_local').startswith(b'\x89PNG'))
        np.testing.assert_array_equal(before,replay._bev_labels('obs_000003',local=True))
        self.assertIsNone(sub.update(frames[4],frames[5],None,CAM,5.))
        self.assertIsNone(sub.grid)
        fresh = sub.update(frames[4],frames[5],relative,CAM,6.)
        self.assertEqual(fresh['segment_start'],4)
        self.assertNotIn('raster',fresh)

    def test_roll_no_wrap_and_unknown(self):
        g=RollingGrid(10,.05,3.)
        x,z=g.indices([-.12,1.13])
        g.odds[z,x]=3
        g.visited[z,x]=True
        g.roll([2.2,1.1])
        x,z=g.indices([-.12,1.13])
        self.assertEqual(g.labels(2)[z,x],2)
        self.assertTrue(g.visited[z,x])
        g.roll([45,-30])
        self.assertFalse(g.labels(3).any() or g.visited.any())

    def test_rays_and_dynamic_clear(self):
        rgb,depth=room(pose())
        g=RollingGrid(10,.05,3.)
        a=RGBDFrame(rgb,depth,CAM,.2,5,0)
        g.integrate(a,pose(),None,CAM,0)
        self.assertTrue((g.labels(0)==1).any())
        # A patch of rays through empty air cannot prove unsupported cells free.
        self.assertFalse(np.any((g.labels(0)==1)&(g.confidence==0)))
        first=g.odds.copy()
        g.integrate(a,pose(),(a,pose()),CAM,1)
        self.assertLess(g.odds.min(),first.min())
        self.assertTrue((g.odds[0]==0).all())
        depth[62:100,80:111]=.09
        b=RGBDFrame(rgb,depth,CAM,.2,5,2)
        self.assertTrue(changed_foreground(b,pose(),(a,pose()))[80,96])
        g.integrate(b,pose(),(a,pose()),CAM,2)
        x,z=g.indices([0,.9])
        self.assertTrue((g.labels(2)[z-1:z+2,x-1:x+2]==3).any())
        g.integrate(b,pose(),(b,pose()),CAM,3)
        self.assertLessEqual(g.odds[z,x],0)
        g.integrate(a,pose(),(b,pose()),CAM,4)
        self.assertFalse((g.labels(8)==3).any())

    def test_occluded_recent_hit_cannot_revert_to_old_free_after_expiry(self):
        rgb,depth = room(pose())
        grid = RollingGrid(10,.05,3.)
        old = RGBDFrame(rgb,depth,CAM,.2,5,0)
        grid.integrate(old,pose(),None,CAM,0)
        nearer = depth.copy()
        nearer[62:100,80:111] = .09
        occupied = RGBDFrame(rgb,nearer,CAM,.2,5,1)
        x,z = grid.indices([0,.9])
        grid.odds[z,x] = -4.
        grid.confidence[z,x] = 2
        grid.integrate(occupied,pose(),(old,pose()),CAM,1)
        self.assertEqual(grid.labels(1)[z,x], 3)
        blind = RGBDFrame(rgb,np.zeros_like(depth),CAM,.2,5,2)
        grid.integrate(blind,pose(),(occupied,pose()),CAM,5)
        self.assertEqual(grid.labels(5)[z,x], 0)

    def test_measured_wall_stays_within_half_a_grid_cell(self):
        rgb,depth = room(pose())
        grid = RollingGrid(10,.05,3.)
        grid.integrate(RGBDFrame(rgb,depth,CAM,.2,5,0),pose(),None,CAM,0)
        z,x = np.nonzero(grid.labels(0)==2)
        centres = (np.column_stack((x,z)) + grid.origin + .5)*grid.cell
        front_wall = centres[(abs(centres[:,0])<.5) & (centres[:,1]>2.8),1]
        self.assertGreater(len(front_wall),10)
        np.testing.assert_allclose(front_wall,3.1,atol=.5*grid.cell+1e-6)

    def test_lower_floor_table_leg_and_missing_depth(self):
        # Raycast a floor 24 cm below nominal, a table and a thin vertical leg.
        v,u=np.indices((CAM.height,CAM.width))
        f=CAM.width/(2*np.tan(np.radians(CAM.hfov/2)))
        rays=np.stack(((u-(CAM.width-1)/2)/f,(v-(CAM.height-1)/2)/f,np.ones_like(u)),axis=-1)
        depth=np.full(u.shape,4.)
        with np.errstate(divide="ignore"):
            floor=(CAM.camera_height+.24)/rays[...,1]
            top=(CAM.camera_height-.58)/rays[...,1]
        depth=np.minimum(depth,np.where(floor>0,floor,np.inf))
        on_top=(top>0)&(top<depth)&(top>2)&(top<2.8)&(abs(rays[...,0]*top)<.5)
        depth[on_top]=top[on_top]
        leg=(abs(rays[...,0]*2-.29)<.035)&(rays[...,1]*2>CAM.camera_height-.58)&(depth>2)
        depth[leg]=2
        rgb=np.zeros((*u.shape,3),np.uint8)
        g=RollingGrid(10,.05,3)
        frame=RGBDFrame(rgb,(depth/10).astype('float32'),CAM,.2,5,0)
        g.integrate(frame,pose(),None,CAM,0)
        labels=g.labels(0)
        for xy in ((.29,2.),(0,2.4)):
            x,z=g.indices(xy);self.assertTrue(np.any(labels[z-1:z+2,x-1:x+2]==2))
        x,z=g.indices([-.85,2.6])
        self.assertEqual(labels[z,x],1)
        self.assertEqual(g.labels(0)[g.indices([0,-2])[1],g.indices([0,-2])[0]],0)
        bad=np.resize(np.array([0.,1.,np.nan,np.inf],np.float32),depth.shape)
        empty=RGBDFrame(rgb,bad,CAM,.2,5,1)
        self.assertFalse(empty.depth.any() or empty.ray_depth.any())
        g.integrate(empty,pose(),None,CAM,1)
        self.assertFalse(g.evidence.any())

    def test_reobserved_upper_landing_and_bounded_clearance(self):
        rgb,depth = room(pose())
        frame = RGBDFrame(rgb,depth,CAM,.2,5,0)
        g = RollingGrid(10,.05,3)
        x,z = g.indices([0.,2.6])
        # Reobserve a horizontal landing from a lower storey. Seed its known
        # world height from earlier RGB-D and leave surrounding cells unknown.
        m = pose()
        m[1,3] = .68
        v,u = np.indices(depth.shape)
        f = frame.K[1,1]
        with np.errstate(divide='ignore'):
            landing = (CAM.camera_height-.68)*f/(v-frame.K[1,2])
        depth = np.where((landing>.2)&(landing<5),landing/10,0).astype('float32')
        g.ground[z-2:z+3,x-2:x+3] = 0
        g.confidence[z-2:z+3,x-2:x+3] = 2
        g.integrate(RGBDFrame(rgb,depth,CAM,.2,5,1),m,None,CAM,1)
        self.assertTrue(g.evidence[z,x+4]&1)
        self.assertFalse(g.evidence[z,x+4]&2)
        # A trusted static obstacle takes multiple independent free votes.
        g = RollingGrid(10,.05,3)
        g.integrate(frame,pose(),None,CAM,0)
        z,x = np.argwhere(g.labels(0)==1)[0]
        g.odds[z,x],g.hits[z,x],g.hit_height[z,x] = 3.,4,.5
        for i in range(1,6):
            previous = g.odds[z,x]
            g.integrate(frame,pose(),None,CAM,i)
            self.assertAlmostEqual(previous-g.odds[z,x],.65,places=5)
            if i==1:
                self.assertEqual(g.labels(i)[z,x],2)
                self.assertTrue(g.evidence[z,x]&16)
        self.assertEqual(g.labels(5)[z,x],0)

    def test_exact_capsule_unknown_margin_and_angled_query(self):
        g=RollingGrid(10,.05,3)
        labels=np.ones((g.n,g.n),'uint8')
        center=np.array([.025,.025])
        # Block starts at z=.35, i.e. .325 m ahead, outside the old rectangular 0.25-m strip.
        labels[107,100]=2
        q=g.corridor(labels,center,np.array([0.,1.]),.10,.6)
        self.assertEqual(q["step_state"],"BLOCKED")
        self.assertAlmostEqual(q["sweep_contact_m"],.225)
        self.assertAlmostEqual(q["obstacle_m"],.325)
        right=g.corridor(labels,center,np.array([1.,0.]),.10,.3)
        self.assertEqual(right["step_state"],"OBSERVED_FREE")
        labels[107,100]=0
        self.assertEqual(g.corridor(labels,center,np.array([0.,1.]),.10,.6)["step_state"],"UNKNOWN")
        labels[:]=1
        labels[:,98]=2
        labels[:,104]=2
        q=g.corridor(labels,center,np.array([0.,1.]),.07,.4,margin=.02)
        self.assertEqual(q["step_state"],"OBSERVED_FREE")
        self.assertTrue(q["margin_risk"])
        self.assertAlmostEqual(q["observed_width_m"],.25)
        labels[:]=1; labels[104,104]=2
        q=g.corridor(labels,center,np.ones(2)/np.sqrt(2),.1,.5)
        self.assertAlmostEqual(q["sweep_contact_m"],np.sqrt(2)*.175-.1,places=3)

    def test_history_reports_signed_rise_only_with_a_tracked_nonconflicting_pose(self):
        memory = SpatialMemory.__new__(SpatialMemory)
        memory.pose = None
        for quality, consistency, expected in (
                ("RELIABLE", "CONSISTENT", -1.4), ("DEGRADED", "NOT_COMPARED", None),
                ("RELIABLE", "CONFLICT", None), ("LOST", "NOT_COMPARED", None)):
            memory.record = dict(quality=quality, base_elevation_m=-1.4,
                                 map_consistency=dict(state=consistency))
            self.assertEqual(memory.history().get("rise_from_start_m"), expected)

    def test_positive_quality_is_diagnostic_only_in_summary_and_bev(self):
        labels = np.zeros((8, 8), dtype="uint8")
        record = dict(quality="RELIABLE", turn_only=False, front={}, cell_m=.05, grid_cells=8,
                      map_consistency={"state": "CONSISTENT"})
        self.assertIsNone(observation_summary(record, False))
        record["turn_only"] = True
        self.assertNotIn("RELIABLE", observation_summary(record, False))
        with patch("PIL.ImageDraw.ImageDraw.text") as text:
            render(labels, record, diagnostics=False)
            self.assertNotIn("RELIABLE", str(text.call_args_list))
            self.assertNotIn("CONSISTENT", str(text.call_args_list))
            render(labels, record)
            self.assertIn("RELIABLE", str(text.call_args_list))
            record["quality"] = "LOST"
            render(labels, record, diagnostics=False)
            self.assertIn("LOST", str(text.call_args_list))

    def test_first_contact_side_is_relative_to_query_heading(self):
        g = RollingGrid(10, .05, 3)
        labels = np.ones((g.n, g.n), dtype="uint8")
        center = np.array([.025, .025])
        def side(direction):
            return g.corridor(labels, center, np.array(direction), .10, .6).get("sweep_region")
        labels[104, 101] = 2
        self.assertEqual(side([0., 1.]), "right")
        labels[104, 99] = 2
        self.assertEqual(side([0., 1.]), "both_sides")
        labels[104, 100] = 2
        self.assertEqual(side([0., 1.]), "center")
        labels[:] = 1
        labels[101, 104] = 2
        self.assertEqual(side([1., 0.]), "left")
        self.assertIsNone(side([-1., 0.]))

    def test_gravity_correction_needs_independent_surfaces_and_consistent_pose(self):
        from havln_agent.rgbd_map.odometry import Odometry
        rgb,depth = room(pose(pitch=-15))
        frame = RGBDFrame(rgb,depth,CAM,.2,5.,0)
        corrected = Odometry.align_to_surfaces(pose(x=.1,yaw=27,pitch=-13),frame)
        np.testing.assert_allclose(corrected,pose(x=.1,yaw=27,pitch=-15),atol=.001)
        conflicting = pose(pitch=10)
        np.testing.assert_array_equal(Odometry.align_to_surfaces(conflicting,frame),conflicting)
        # Remove everything except the floor. Its normal alone cannot disambiguate a ramp.
        world_y = frame.points @ pose(pitch=-15)[1,:3]
        depth[abs(world_y-CAM.camera_height)>.005] = 0
        self.assertIsNone(RGBDFrame(rgb,depth,CAM,.2,5.,1).floor_pitch)

    def test_local_retry_pose_requires_consensus_at_body_and_forward_tip(self):
        m = SpatialMemory.__new__(SpatialMemory)
        before, after, current = [SimpleNamespace(index=i) for i in (7,8,15)]
        m.frame, m.index, m.cam, m.grid = current, 15, CAM, SimpleNamespace(cell=.05)
        poses = {7:pose(), 8:pose(z=.03), 15:pose(z=.03,yaw=15)}
        def match(a,b,**kwargs):
            return np.linalg.inv(poses[b.index]) @ poses[a.index], {}
        m.vo = SimpleNamespace(match=match)
        stop, body = m.local_retry_pose(before,after,(0.,.03))
        np.testing.assert_allclose(stop,[0.,.03],atol=1e-8)
        np.testing.assert_allclose(body,[0.,.03,15.],atol=1e-8)
        self.assertIsNone(m.local_retry_pose(before,after,(0.,.20)))
        m.vo.match = lambda a,b,**kw: (pose(yaw=15),{}) if a is after else match(a,b)
        self.assertIsNone(m.local_retry_pose(before,after,(0.,.03)))
        m.vo.match = lambda a,b,**kw: (None,{})
        self.assertIsNone(m.local_retry_pose(before,after,(0.,.03)))

    def test_turn_away_requires_one_observed_full_body_sweep(self):
        m = SpatialMemory(CAM,CFG)
        m.quality = "RELIABLE"
        for side,sign in (("right",1),("left",-1)):
            m.pose = pose(x=sign*.015)
            m.raster = np.ones_like(m.grid.hits)
            m.raster[104,102 if sign==1 else 97] = 2
            w = dict(evidence="historical_occupancy",sweep_region=side,estimated_sweep_entry_m=.15)
            self.assertEqual(m.observed_turn_from_flank(w),-sign * CAM.turn_angle)
            m.raster[104,99 if sign==1 else 100] = 0
            self.assertIsNone(m.observed_turn_from_flank(w))
            m.raster[:] = 1
            self.assertIsNone(m.observed_turn_from_flank(w))

    def test_wider_turn_requires_measured_clearance_and_consistent_history(self):
        m = SpatialMemory(CAM,CFG)
        m.quality = "RELIABLE"
        for side,sign,ix in (("right",1,101),("left",-1,98)):
            m.pose = pose(x=sign*.015)
            m.raster = np.ones_like(m.grid.hits)
            m.raster[104,ix] = 2
            w = dict(evidence="historical_occupancy",sweep_region=side,estimated_sweep_entry_m=.106)
            self.assertEqual(m.local(-sign*15,.25)["step_state"],"BLOCKED")
            self.assertEqual(m.observed_turn_from_flank(w),-sign*30)
            m.grid.consistency = {"state":"CONFLICT"}
            m.record["map_consistency"] = {"state":"NOT_COMPARED"}  # Duplicate frame after conflict.
            self.assertIsNone(m.observed_turn_from_flank(w))
            m.grid.consistency = {"state":"CONSISTENT"}
            for state in (0,2,3,17):
                m.raster[104,97 if sign==1 else 102] = state
                self.assertIsNone(m.observed_turn_from_flank(w))

    def test_missing_or_parallel_margin_at_one_turn_does_not_request_two(self):
        m = SpatialMemory(CAM,CFG)
        m.pose, m.quality = pose(), "RELIABLE"
        w = dict(evidence="historical_occupancy",sweep_region="right",estimated_sweep_entry_m=.15)
        for state,margin in (("UNKNOWN",False),("OBSERVED_FREE",True)):
            with patch.object(m,"local",return_value=dict(step_state=state,margin_risk=margin,
                              height_edge_within_step=False,margin_contact={"closing":False})) as query:
                self.assertIsNone(m.observed_turn_from_flank(w))
                query.assert_called_once_with(-CAM.turn_angle,CAM.forward_step)

    def test_old_start_overlap_can_select_a_view_without_releasing_a_step(self):
        m = SpatialMemory(CAM,CFG)
        m.pose, m.quality = pose(), "RELIABLE"
        w = dict(evidence="historical_occupancy",sweep_region="right",estimated_sweep_entry_m=0.)
        toward = dict(step_state="BLOCKED",height_edge_within_step=False,margin_risk=False,
                      sweep_region="right",sweep_contact_m=.08,obstacle_source="history")
        initial = dict(toward, sweep_contact_m=0., history_ahead=None)
        for extra,expected in (({}, -30), ({"dynamic_m":.03}, None),
                               ({"height_edge_within_step":True},None), ({"step_hazard":toward}, None)):
            with patch.object(m,"local",side_effect=lambda a,s: dict(initial,**extra) if a==-30 else toward):
                advice = m.flank_turn_advice(w)
                self.assertEqual(advice, None if expected is None else
                                 dict(response="turn_to_inspect",turn_right_deg=expected))
                self.assertIsNone(m.observed_turn_from_flank(w))

    def test_uncertain_turn_requires_old_margin_on_warned_side(self):
        m = SpatialMemory(CAM,CFG)
        m.pose, m.quality = pose(), "RELIABLE"
        w = dict(evidence="historical_occupancy", sweep_region="left", estimated_sweep_entry_m=.12)
        blocked = dict(step_state="BLOCKED", sweep_contact_m=.08, sweep_region="left",
                       height_edge_within_step=False, margin_risk=False)
        for side, source, expected in (("left","history",30), ("right","history",None),
                                       ("left","current_view",None)):
            margin = dict(closing=True,obstacle_source=source,sweep_region=side,first_contact_kind="occupancy")
            wider = dict(step_state="OBSERVED_FREE",height_edge_within_step=False,margin_risk=True,margin_contact=margin)
            with patch.object(m, "local", side_effect=lambda angle, dist: wider if angle==30 else blocked):
                self.assertEqual(m.flank_turn_advice(w), None if expected is None else
                                 dict(response="turn_to_inspect",turn_right_deg=expected))

    def test_contact_source_follows_sweep_entry_and_keeps_live_hazard(self):
        g = RollingGrid(10,.05,3.)
        labels = np.zeros_like(g.hits)
        labels[105,100] = labels[104,102] = 2
        g.current_hits = np.zeros_like(g.visited)
        g.current_hits[104,102] = True
        view = g.corridor(labels,np.zeros(2),np.array([0.,1.]),.10,1.)
        self.assertEqual((view["obstacle_source"],view["sweep_region"]),("history","center"))
        self.assertAlmostEqual(view["sweep_contact_m"],.15)
        self.assertEqual(view["step_hazard"]["obstacle_source"],"current_view")
        self.assertEqual(view["step_hazard"]["sweep_region"],"right")

    def test_margin_has_its_own_contact_and_ignores_parallel_or_receding_wall(self):
        grid = RollingGrid(10,.05,3.)
        labels = np.ones_like(grid.hits)
        labels[101,97] = labels[120,102] = 2
        grid.current_hits = np.zeros_like(grid.visited)
        grid.current_hits[120,102] = True
        center = np.array([.01,.015])
        def query(direction):
            return grid.corridor(labels,center,np.array(direction),.10,2.,margin=.02)
        front = query([0.,1.])
        self.assertEqual((front["sweep_region"],front["obstacle_source"]),("right","current_view"))
        self.assertGreater(front["sweep_contact_m"],.25)
        self.assertEqual(front["margin_contact"],dict(sweep_region="left",sweep_contact_m=0.,
                         first_contact_kind="occupancy",obstacle_source="history",closing=True))
        labels[:,97] = 2
        self.assertFalse(query([0.,1.])["margin_contact"]["closing"])
        self.assertFalse(query([1.,0.])["margin_contact"]["closing"])
        labels[103,102] = 2
        self.assertEqual(query([0.,1.])["step_state"],"BLOCKED")
        self.assertNotIn("margin_contact",query([0.,1.]))

    def test_starting_overlap_does_not_hide_which_flank_the_step_enters(self):
        g = RollingGrid(10,.05,3.)
        labels = np.ones_like(g.hits)
        labels[99,98] = 2  # Behind the base, on the left.
        def front():
            return g.corridor(labels,np.zeros(2),np.array([0.,1.]),.10,1.)
        self.assertEqual(front()["sweep_contact_m"],0.)
        self.assertIsNone(front()["history_ahead"])
        labels[104,101] = 2
        ahead = front()["history_ahead"]
        self.assertEqual(ahead["sweep_region"],"right")
        self.assertTrue(0 < ahead["sweep_contact_m"] < .25)
        labels[104,101] = 3
        self.assertEqual(front()["step_hazard"]["first_contact_kind"],"dynamic")
        labels[104,101] = 1
        labels[101,101] = 2  # A contact ahead of centre closes even at zero entry.
        self.assertEqual(front()["history_ahead"]["sweep_region"],"right")

    def test_historical_probe_uses_rotated_camera_and_measured_elevation(self):
        m = SpatialMemory(CAM,CFG)
        m.pose = pose(yaw=90)
        m.pose[1,3] = .25
        m.quality = "RELIABLE"
        m.raster = np.ones_like(m.grid.hits)
        m.raster[98,104] = 2
        m.grid.hits[98,104] = 2
        m.grid.hit_height[98,104] = .50
        m.grid.current_hits = np.zeros_like(m.grid.visited)
        self.assertEqual(m.local()["sweep_region"],"right")
        np.testing.assert_allclose(m.local()["history_probe_camera_m"],[.075,.50,.225])
        self.assertNotIn("history_probe_camera_m",m.query("query_local_map"))
        for h in (-.30, CAM.robot_height):
            m.grid.hit_height[98,104] = h
            self.assertNotIn("history_probe_camera_m",m.local())
        m.grid.hit_height[98,104] = -.15  # 10 cm above the present base on a lower floor.
        self.assertIn("history_probe_camera_m",m.local())
        m.grid.consistency = {"state":"CONFLICT"}
        self.assertNotIn("history_probe_camera_m",m.local())
        m.grid.consistency = {"state":"CONSISTENT"}
        m.grid.current_hits[98,104] = True
        self.assertNotIn("history_probe_camera_m",m.local())

    def test_tied_historical_and_current_contacts_report_only_measured_flank(self):
        g = RollingGrid(10,.05,3.)
        labels = np.zeros_like(g.hits)
        labels[104,99] = labels[104,101] = 2
        g.current_hits = np.zeros_like(g.visited)
        g.current_hits[104,101] = True
        view = g.corridor(labels,np.array([.025,.025]),np.array([0.,1.]),.10,1.)
        self.assertEqual((view["obstacle_source"],view["sweep_region"]),("current_view","right"))

    def test_measured_traverse_retires_only_enclosed_historical_body_hits(self):
        g = RollingGrid(10,.05,3.)
        g.odds.fill(2.)
        g.hit_height.fill(.5)
        g.hit_height[102,100] = 1.6
        crossed = g.traversed_cells(np.zeros(2),np.array([0.,.25]),.10,0.,1.5)
        cells = set(zip(*crossed))
        self.assertIn((103,100),cells)
        self.assertNotIn((102,100),cells)
        self.assertNotIn((103,102),cells)
        self.assertTrue(g.visited[103,100])

    def test_detached_view_requires_measured_pitch_for_body_hazard(self):
        for pitch in (0,-20):
            rgb,depth = room(pose(pitch=pitch))
            depth[65:85,90:102] = .026
            mapper = SpatialMemory(CAM,CFG)
            mapper.vo = None
            row = mapper.update(rgb,depth,0,0)
            self.assertAlmostEqual(mapper.frame.floor_pitch,pitch,delta=.1)
            self.assertEqual(row["front"]["step_state"],"BLOCKED")
            self.assertEqual(row["front"]["terrain"],"UNKNOWN")
            self.assertFalse(mapper.grid.visited.any())
            row = mapper.update(rgb,np.full_like(depth,.026),1,1)
            self.assertEqual(row["front"]["step_state"],"UNKNOWN")

    def test_local_motion_measures_only_adjacent_level_views_without_reanchoring(self):
        mapper = SpatialMemory(CAM, CFG)
        before = RGBDFrame(*room(pose()), CAM, .2, 5, 10)
        mapper.frame = RGBDFrame(*room(pose(.07, .20)), CAM, .2, 5, 11)
        measured = mapper.adjacent_level_motion(before)
        np.testing.assert_allclose(measured, [.07, .20], atol=.015)
        self.assertEqual(mapper.quality, "LOST")
        self.assertIsNone(mapper.pose)
        self.assertIsNone(mapper.vo.last)
        mapper.frame.index += 1
        self.assertIsNone(mapper.adjacent_level_motion(before))

    def test_height_evidence(self):
        g=RollingGrid(10,.05,3.)
        def terrain():
            return g.terrain(np.zeros(2),np.array([0,1]),.1,1.,0.,.2)
        self.assertEqual(terrain(),"UNKNOWN")
        g.confidence[:]=2
        self.assertEqual(terrain(),"OBSERVED_LEVEL")
        g.ground[106:]=-.15
        self.assertEqual(terrain(),"POSSIBLE_STEP_DOWN")
        g.ground[106:]=-.35
        self.assertEqual(terrain(),"DROP")


class PipelineTests(unittest.TestCase):
    def test_modes_causal_replay_and_no_pose_dependency(self):
        from test_codex_navigation import FakeHabitat, camera
        from havln_agent.codex_episode import CodexEpisode
        from havln_agent.codex_mcp import MCPServer
        from havln_agent.replay_server import ReplaySource, EpisodeReplay
        from scripts.pack_agent_diagnostics import pack
        from PIL import Image
        import io
        with tempfile.TemporaryDirectory() as tmp, patch("havln_agent.codex_episode.read_planar_pose",
                side_effect=AssertionError("navigation used simulator pose")), patch(
                "havln_agent.codex_episode.read_agent_pose", create=True, side_effect=AssertionError("privileged pose")):
            for mode in ("baseline","passive","active"):
                root=Path(tmp)/mode
                episode=CodexEpisode(FakeHabitat(),camera(),1,"test",8,root,
                                     spatial_mode=mode,spatial_settings=CFG)
                mcp=MCPServer(episode)
                names=[t["name"] for t in mcp._dispatch("tools/list",{})["tools"]]
                self.assertEqual("query_local_map" in names,mode=="active")
                content=mcp._dispatch("tools/call",dict(name="observe",arguments={}))["content"]
                self.assertEqual([part["type"] for part in content],["text","image","image"])
                info=json.loads(content[0]["text"])
                self.assertTrue(info["depth_sent"])
                if mode!="active":
                    self.assertNotIn("spatial",info)
                else:
                    count=episode.observation_count
                    for name in names[2:]:
                        reply=mcp._dispatch("tools/call",dict(name=name,arguments={}))
                        self.assertFalse(reply["isError"])
                        self.assertEqual(len(reply["content"]),2 if name=="get_bev_image" else 1)
                    self.assertEqual(count,episode.observation_count)
                episode.step(["MOVE_FORWARD"])
                episode.step(["STOP"])
                log=episode.directory/"spatial.jsonl"
                self.assertEqual(log.exists(),mode in ("active","passive"))
                if log.exists():
                    rows=[json.loads(line) for line in log.read_text().splitlines()]
                    self.assertEqual(len(rows),episode.observation_count)
                    self.assertEqual(len({r["observation_id"] for r in rows}),len(rows))
                    r=EpisodeReplay(ReplaySource(root),"test-1")
                    png=r.frame(rows[0]["observation_id"],"bev")
                    self.assertEqual(png,render(decode(rows[0]),rows[0]))
                    self.assertEqual(Image.open(io.BytesIO(png)).size,(300,337))
                    self.assertEqual(r.frame(rows[0]['observation_id'],'bev_diff'),
                                     render(decode(rows[0]),rows[0],'bev_diff',
                                            np.zeros_like(decode(rows[0]))))
                    r.frame(rows[-1]['observation_id'],'bev_clearance')
                    self.assertEqual(r.frame(rows[0]['observation_id'],'bev'),png)
                    self.assertTrue(r.frame(rows[0]['observation_id'],'metric_depth').startswith(b'\x89PNG'))
                    dest=Path(tmp)/(mode+".zip")
                    pack(root,dest,frames="none")
                    self.assertEqual(EpisodeReplay(ReplaySource(dest),"test-1").frame(
                        rows[-1]["observation_id"],"bev"),r.frame(rows[-1]["observation_id"],"bev"))

class OdometryTests(unittest.TestCase):
    def setUp(self):
        try:
            import open3d
        except ImportError:
            self.skipTest("requires optional Docker Open3D")
        self.m=SpatialMemory(CAM,CFG)
        self.assertIsNotNone(self.m.vo,self.m.backend)

    def update(self,M,n):
        return self.m.update(*room(M),n,float(n))

    def test_gpu_resource_retry_uses_same_pair_and_still_requires_geometry(self):
        vo = self.m.vo
        a, b = [RGBDFrame(*room(pose(z=z)),CAM,.2,5,i) for i,z in enumerate([0.,.10])]
        vo.device = vo.o3d.core.Device("CUDA:0")
        hybrid = vo._hybrid
        message = "Open3D " + "x"*180 + " Unable to create cublas handle for device 0"
        def fail_gpu(a, b, seed, foreground_a, foreground_b, device):
            if str(device).startswith("CUDA"):
                raise RuntimeError(message)
            return hybrid(a, b, seed, foreground_a, foreground_b, device)
        with patch.object(vo, "_hybrid", side_effect=fail_gpu) as register:
            motion, stats = vo.match(a,b)
            self.assertIsNotNone(motion)
            self.assertAlmostEqual(motion[2,3], -.1, delta=.02)
            self.assertEqual(stats["registration_device"], "CPU:0")
            self.assertEqual(vo.gpu_failure["detail"], message)
            self.assertEqual(vo.gpu_failure["first_frame"], 1)
            self.assertIsNotNone(vo.match(a,b,flow=True)[0])
            self.assertEqual([str(c.args[-1]) for c in register.call_args_list],
                             ["CUDA:0", "CPU:0", "CPU:0"])

        b.index += 1
        vo.gpu_retry_after = 0.  # cooldown elapsed
        with patch.object(vo,"_hybrid",side_effect=[RuntimeError("CUDA: unknown error"),pose(z=2)]):
            motion, stats = vo.match(a,b)
            self.assertIsNone(motion)
            self.assertEqual(stats["reason"], "hybrid_verification_failed")
        b.index += 1
        vo.gpu_retry_after = 0.
        with patch.object(vo,"_hybrid",side_effect=RuntimeError("unsupported tensor dtype")) as register:
            self.assertIsNone(vo.match(a,b)[0])
            self.assertEqual([str(c.args[-1]) for c in register.call_args_list], ["CUDA:0"])

    def test_full_turn_registers_same_wall(self):
        reliable = 0
        for i,angle in enumerate(range(0,361,15)):
            before = self.m.grid.odds.copy()
            row=self.update(pose(yaw=angle),i)
            if row['quality']!='RELIABLE':
                np.testing.assert_array_equal(self.m.grid.odds,before)
                self.assertIsNone(row['world_from_camera'])
                self.assertIsNone(row['update_evidence'])
                continue
            reliable += 1
            self.assertLess(np.linalg.norm(self.m.pose[:3,3]),.045)
        self.assertGreaterEqual(reliable,22)
        self.assertEqual(row['quality'],'RELIABLE')
        np.testing.assert_allclose(self.m.pose[:3,:3],np.eye(3),atol=.035)
        g=self.m.grid
        z,x=np.nonzero(g.labels(self.m.stamp)==2)
        wx,wz=((np.column_stack((x,z))+g.origin+.5)*g.cell).T
        wall=(abs(wx)<.8)&(wz>2.)
        self.assertGreater(wall.sum(),12)
        self.assertLess(np.quantile(abs(wz[wall]-3.1),.95),.08)

    def test_translation_rotation_tilt_and_stationary(self):
        self.update(pose(),0)
        for n,M in enumerate((pose(z=.14),pose(z=.14,yaw=13),pose(z=.14,yaw=13,pitch=-16),
                               pose(z=.14,yaw=13,pitch=-16)),1):
            row=self.update(M,n)
            self.assertEqual(row['quality'],'RELIABLE',row['registration'])
            np.testing.assert_allclose(self.m.pose[:3,3],M[:3,3],atol=.035)
            np.testing.assert_allclose(self.m.pose[:3,:3],M[:3,:3],atol=.026)
        self.assertTrue(row['stationary'])

    def test_loop_correction_must_agree_at_body_and_next_step(self):
        self.update(pose(),0)
        for i,(corrected,expected) in enumerate(((pose(x=.01),True),(pose(x=.08),False),
                                                  (pose(yaw=12),False)),1):
            previous = (self.m.frame,pose())
            with patch.object(self.m.vo,"locate",return_value=(
                    corrected,"RELIABLE",dict(reference=i-1,matched_key=0),previous)):
                self.m.vo.adjacent = np.eye(4)
                row = self.update(pose(),i)
            self.assertEqual(row["registration"]["adjacent_sweep_agrees"],expected)

    def test_duplicate_verified_view_skips_registration_and_fusion(self):
        self.update(pose(),0)
        rgb,depth = room(pose(z=.1))
        self.assertEqual(self.m.update(rgb,depth,1,1)['quality'],'RELIABLE')
        odds = self.m.grid.odds.copy()
        with patch.object(self.m.vo,'match',side_effect=AssertionError("redundant registration")):
            row = self.m.update(rgb.copy(),depth.copy(),2,2)
        self.assertEqual(row['registration']['reason'],'identical_verified_rgbd')
        self.assertEqual(row['fusion_ms'],0.)
        self.assertTrue(row['stationary'])
        np.testing.assert_array_equal(odds,self.m.grid.odds)

    def test_different_rgb_resolution_can_reuse_identical_frame_without_aliasing_input(self):
        rgb, depth = room(pose())
        rgb = rgb[::2,::2].copy()
        self.m.update(rgb,depth,0,0.)
        with patch("havln_agent.rgbd_map.memory.RGBDFrame", side_effect=AssertionError("rebuilt features")):
            self.m.update(rgb.copy(),depth.copy(),1,1.)
        self.assertEqual(self.m.frame.index,1)
        old = self.m.frame
        rgb[0,0] ^= 255
        self.m.update(rgb,depth,2,2.)
        self.assertIsNot(self.m.frame.points, old.points)

    def test_lost_pairs_measure_local_motion_without_advancing_global_history(self):
        rgb,z = room(pose())
        self.m.update(np.zeros_like(rgb),z*0,0,0)
        self.update(pose(),1)
        row = self.update(pose(z=.15),2)
        self.assertEqual(row["quality"],"LOST")
        self.assertIsNone(row["world_from_camera"])
        self.assertAlmostEqual(row["local_camera_displacement_m"],.15,delta=.025)
        self.assertEqual(row["measured_path_m"],0)
        self.assertFalse(self.m.grid.visited.any())

    def test_missing_initial_depth_recovers_only_with_verified_origin(self):
        rgb,z=room(pose())
        self.m.update(rgb,z*0,0,0)
        first=self.update(pose(),1)
        self.assertIsNone(first["body"])
        recovered=self.update(pose(z=.07),2)
        self.assertEqual(recovered["registration"]["reason"],"verified_rgb_origin_resection")
        np.testing.assert_allclose(self.m.pose[:3,3],[0.,0.,.07],atol=.02)
        self.assertIsNone(recovered["moved_m"])

    def test_double_resection_recovers_world_pose_from_non_origin_anchor(self):
        reference = pose(x=.45,yaw=10)
        frame = RGBDFrame(*room(reference),CAM,.2,5,7)
        vo = self.m.vo
        vo.keys.append((frame,reference))
        vo.last = vo.keys[-1]
        first = RGBDFrame(*room(reference),CAM,.2,5,20)
        second_pose = reference @ pose(z=.07)
        second = RGBDFrame(*room(second_pose),CAM,.2,5,21)
        self.assertIsNone(vo.recover_keyframe(first,None))
        relative,_ = vo.match(first,second,flow=True)
        recovered,info = vo.recover_keyframe(second,relative)
        self.assertEqual(info["matched_key"],7)
        np.testing.assert_allclose(recovered,second_pose,atol=.025)

    def test_loop_correction_does_not_draw_or_count_the_pose_jump(self):
        self.update(pose(),0)
        self.update(pose(),1)
        previous = self.m.vo.last
        self.m.vo.adjacent = np.eye(4)
        traveled = self.m.travel
        with patch.object(self.m.vo,"locate",return_value=(
                pose(x=.55),"RELIABLE",dict(matched_key=0,reference=1),previous)):
            row = self.update(pose(),2)
        self.assertAlmostEqual(row["moved_m"],0.)
        self.assertAlmostEqual(self.m.travel,traveled)
        x,z = self.m.grid.indices([.275,0])
        self.assertFalse(self.m.grid.visited[z,x])

    def test_identical_featureless_origin_cannot_validate_motion(self):
        rgb,depth = room(pose())
        rgb[:] = 0
        self.m.update(rgb,depth,0,0)
        row = self.m.update(rgb,depth,1,1)
        self.assertEqual(row['quality'],'LOST')
        self.assertIsNone(row['stationary'])

    def test_lost_and_keyframe_recovery(self):
        rgb,z=room(pose())
        first=self.m.update(rgb,z,0,0)
        orig=self.m.grid.odds.copy()
        self.assertIsNone(self.m.update(rgb,z,0,0))
        np.testing.assert_equal(orig,self.m.grid.odds)
        self.m.update(rgb,z*0,1,1)
        self.assertEqual(self.m.quality,'LOST')
        self.assertIsNone(self.m.history()['stationary'])
        for n in (2,3):
            row=self.update(pose(yaw=180),n)
            self.assertNotEqual(row['quality'],'RELIABLE')
            self.assertIsNone(row['body'])
        np.testing.assert_equal(orig,self.m.grid.odds)
        row=self.update(pose(),4)
        self.assertEqual(row['quality'],'RELIABLE')
        self.assertIsNone(row['moved_m'])
        second=SpatialMemory(CAM,CFG)
        self.assertFalse(second.trail or second.grid.visited.any())
        self.assertEqual(len(second.vo.keys),0)
        self.assertEqual(render(decode(first),first)[:4],b'\x89PNG')

    def test_geometric_relocalization_after_turn(self):
        for n,angle in enumerate(range(0,101,10)):
            row=self.update(pose(yaw=angle),n)
            self.assertEqual(row['quality'],'RELIABLE' if n else 'DEGRADED',row['registration'])
        rgb,z=room(pose())
        self.m.update(rgb,z*0,11,11)
        row=self.update(pose(),12)
        self.assertEqual(row['quality'],'RELIABLE',row['registration'])
        self.assertEqual(row['registration']['matched_key'],0)
        self.assertIsNone(row['moved_m'])
        self.assertFalse(row['revisit'])  # rotation alone, no departure
        np.testing.assert_allclose(self.m.pose,np.eye(4),atol=.012)

    def test_return_to_observed_place(self):
        found=[]
        for i,z in enumerate(list(np.linspace(0,1.2,9))+list(np.linspace(1.05,0,8))):
            row=self.update(pose(z=z),i)
            self.assertEqual(row["quality"],"RELIABLE" if i else "DEGRADED",row["registration"])
            if row["registration"].get("verified_place") is not None:
                found.append(i)
        self.assertTrue(found)
        self.assertGreater(min(found),8)

    def test_dynamic_foreground_and_unobservable_motion(self):
        self.update(pose(),0)
        rgb,z=room(pose(z=.09))
        # Measured foreground moves against static background.
        z[50:92,64:105]=.08
        rgb[50:92,64:105]=100
        row=self.m.update(rgb,z,1,1)
        self.assertEqual(row['quality'],'RELIABLE',row['registration'])
        self.assertAlmostEqual(row['moved_m'],.09,delta=.035)
        self.assertTrue((self.m.grid.labels(1)==3).any())
        row=self.m.update(np.zeros_like(rgb),z,2,2)
        self.assertIsNone(row['moved_m'])
        self.assertIn('optical_return_m',self.m.local())


if __name__=='__main__':
    unittest.main()
