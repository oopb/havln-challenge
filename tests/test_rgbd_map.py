"""Analytic metric room with independently rendered colour and axial depth."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from havln_agent.perception import Camera
from havln_agent.rgbd_map.display import decode, render
from havln_agent.rgbd_map.grid import RollingGrid, body_pose, changed_foreground
from havln_agent.rgbd_map.memory import SpatialMemory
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
            self.assertEqual(row['quality'],'RELIABLE',row['registration'])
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
            self.assertEqual(row["quality"],"RELIABLE",row["registration"])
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
