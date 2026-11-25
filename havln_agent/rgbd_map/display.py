"""Causal compact BEV display records. Decoding requires only NumPy and Pillow."""
import base64
import io
import zlib

import numpy as np
from PIL import Image, ImageDraw

from ..pillow_compat import RESAMPLING


def encode(labels, previous=None):
    delta = labels if previous is None else np.bitwise_xor(labels,previous)
    return base64.b64encode(zlib.compress(delta.tobytes(),3)).decode('ascii')


def decode(record, previous=None):
    n = record["grid_cells"]
    if not 8 <= n <= 512:
        raise ValueError("invalid BEV dimensions")
    payload = zlib.decompressobj().decompress(base64.b64decode(record["raster"]),n*n+1)
    labels = np.frombuffer(payload,'uint8').reshape(n,n)
    return labels if record["checkpoint"] else np.bitwise_xor(labels,previous)


PALETTE = np.array([[49,54,64],[210,221,216],[218,117,65],[236,50,125],
                    [54,175,214]],dtype='uint8')


def debug_colors(labels, record, channel, before=None):
    from .traversability import footprint_map
    occupancy = labels & 3
    if channel=="bev_class":
        evidence = record.get("update_evidence")
        if evidence is None:
            raise FileNotFoundError("No fusion for this observation")
        bits = decode(dict(record,raster=evidence,checkpoint=True))
        rgb = PALETTE[np.zeros_like(labels)]
        rgb[bits&1!=0] = [62,145,104]
        rgb[bits&8!=0] = PALETTE[1]
        rgb[bits&2!=0] = PALETTE[2]
        rgb[bits&4!=0] = PALETTE[3]
        return rgb,"green:support  pale:free  orange:hit  pink:moving"
    if channel=="bev_diff":
        rgb = PALETTE[np.zeros_like(labels)]
        changed = before!=occupancy
        rgb[changed] = PALETTE[occupancy[changed]]
        rgb[changed & (occupancy==0)] = [120,103,161]
        if record.get("update_evidence"):
            bits = decode(dict(record,raster=record["update_evidence"],checkpoint=True))
            rgb[bits&16!=0] = [255,220,25]
        return rgb,"changed cells   yellow:conflict  violet:now unknown"
    if channel=="bev_clearance":
        risk = occupancy.copy()
        risk[labels&16!=0] = 2
        mask = footprint_map(risk,record["cell_m"],record["reference_radius_m"])
        margin = footprint_map(risk,record["cell_m"],record["reference_radius_m"]+record["safety_margin_m"])
        rgb = PALETTE[mask]
        rgb[(margin==2)&(mask!=2)] = [229,198,87]
        return rgb,"body centre: orange:risk  yellow:margin  grey:unknown"
    rgb = PALETTE[occupancy]
    visited = labels&8!=0
    rgb[visited & (occupancy<2)] = PALETTE[4]
    rgb[visited & (occupancy==2)] = [141,105,211]
    return rgb,"free:pale  hit:orange  moving:pink  path:blue"


def cloud_colors(frame,record,camera):
    from .odometry import transform
    pose = np.asarray(record["world_from_camera"])
    pts = transform(frame.points[frame.depth>0],pose)
    x,z = (np.floor((pts[:,[0,2]]+[camera.camera_x,camera.camera_z])/record["cell_m"]).astype(int)
           -record["origin_cell"]).T
    n = record["grid_cells"]
    inside = (x>=0)&(x<n)&(z>=0)&(z<n)
    rgb = PALETTE[np.zeros((n,n),dtype='uint8')]
    intensity = np.clip((camera.camera_height-pts[:,1]+.5)/2.5,0,1)
    value = (255*intensity[inside]).astype('uint8')
    rgb[z[inside],x[inside]] = np.stack((value,np.full_like(value,160),255-value),axis=1)
    return rgb


def render(labels, record, channel="bev", before=None, cloud=None, *, diagnostics=True, markers=()):
    if cloud is not None:
        rgb,note = cloud,"point returns: blue=low  red=high (-0.5 to 2m)"
    elif record.get("raster_version")==2:
        rgb,note = debug_colors(labels,record,channel,before)
    else:
        rgb,note = PALETTE[labels],"free:pale  hit:orange  moving:pink  path:blue"
    image = Image.fromarray(rgb[::-1]).resize((300,300),RESAMPLING.NEAREST)
    canvas = Image.new("RGB",(300,337),(28,33,42))
    canvas.paste(image,(0,0))
    draw = ImageDraw.Draw(canvas)
    pose = record.get("body")
    scale = 300 / record["grid_cells"]
    if channel=="bev":
        for entry in markers:
            cell = np.asarray(entry["xz_m"])/record["cell_m"]-record["origin_cell"]
            x,y = cell[0]*scale,300-cell[1]*scale
            color = "lime" if entry["kind"]=="observed_surface" else "white"
            draw.rectangle((x-3,y-3,x+3,y+3),outline=color,width=2)
            draw.text((min(x+4,275),max(0,y-11)),str(entry["id"]),fill=color,
                      stroke_width=1,stroke_fill="black")
    if pose:
        cell = np.array(pose[:2])/record["cell_m"]-record["origin_cell"]
        x,y = cell[0]*scale,300-cell[1]*scale
        theta = np.radians(pose[2])
        draw.ellipse((x-3,y-3,x+3,y+3),fill="yellow")
        draw.line((x,y,x+12*np.sin(theta),y-12*np.cos(theta)),fill="yellow",width=3)
    draw.text((3,300),note if diagnostics else "pale:observed  orange:hit  pink:moving  blue:path",fill="white")
    draw.line((5,328,5+scale/record["cell_m"],328),fill="white",width=2)
    caption = "1 m"
    if diagnostics or record["quality"] != "RELIABLE":
        caption += "   VO " + record["quality"]
    consistency = record.get("map_consistency",{}).get("state","?")
    if diagnostics or consistency == "CONFLICT":
        caption += "   map " + consistency
    draw.text((9+scale/record["cell_m"],317),caption,fill="white")
    buf = io.BytesIO()
    canvas.save(buf,format="PNG")
    return buf.getvalue()
