"""Blender background only. Arguments after --: Blender Studio bundle .blend, new output directory."""
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

source, dest = map(Path, sys.argv[sys.argv.index('--') + 1:])
dest.mkdir(parents=True, exist_ok=False)
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(source)) as (available, data):
    data.objects = [n for n in available.objects if n.startswith('GEO-body_') and '_realistic' in n]
for obj in data.objects:
    bpy.context.scene.collection.objects.link(obj)
bpy.context.view_layer.update()

# Blender axes: X left, -Y forward, Z up. Arm pivots follow the visible anatomy, independent of the cloth clearance.
bones = {'pelvis': ((0,0,.90),(0,0,1.05),None),
         'torso': ((0,0,1.05),(0,0,1.50),'pelvis'),
         'head': ((0,0,1.50),(0,0,1.81),'torso')}
for sign, side in [(1,'L'),(-1,'R')]:
    for name, x, a, b, parent in [
        ('upperArm',.22,1.41,1.11,'torso'),('forearm',.22,1.11,.85,'upperArm'+side),
        ('thigh',.1,.90,.45,'pelvis'),('shin',.1,.45,.015,'thigh'+side)]:
        bones[name+side] = ((sign*x,0,a),(sign*x,0,b),parent)

def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)

def fit(vertices, male):
    # The two rest poses have different stances, elbow height and spine curvature.
    x, y, z = vertices.T
    ax = abs(x)
    sign = np.sign(x)
    low, high = z.min(), z.max()
    hip, knee, shoulder, neck = (.837,.45,1.34,1.43) if male else (.821,.433,1.30,1.39)
    elbow, wrist = (1.068,.895) if male else (1.041,.857)
    def curve(h, v):
        return np.interp(z,h,v)
    torso_z = curve([low,knee,hip,shoulder,neck,high],[.015,.45,.90,1.41,1.5,1.81])
    arm_z = curve([wrist-.2,wrist,elbow,shoulder,neck],[.65,.85,1.11,1.41,1.50])
    # Separate the hand from the thigh and blend into the deltoid above the armpit.
    edge = curve([.70,.89,1.06,shoulder,neck],[.30,.24,.188 if male else .166,.16 if male else .14,.19])
    width = .009 + .047*smooth(shoulder-.16, shoulder, z)
    arm = smooth(edge-width,edge+width,ax)*smooth(.61,.69,z)
    arm_center = curve([wrist-.16,wrist,elbow,shoulder,neck],
                       [.43,.36,.297,.184,.15] if male else [.403,.34,.24,.155,.13])
    arm_depth = curve([wrist-.16,wrist,elbow,shoulder],[-.106,-.041,.003,.005] if male else [-.07,-.025,.03,.004])
    leg = 1-smooth(hip-.18,hip,z)
    stance = curve([low,.09,knee,hip],[.194,.174,.131,.1] if male else [.139,.125,.104,.1])
    # Smooth, matte suit silhouette. Reduce abdominal depth under the simulated bodice.
    face = smooth(shoulder,neck+.03,z)
    tx = x*(.94+.06*face) + sign*(.1-.94*stance)*leg*smooth(0,.04,ax)
    mid = curve([low,.09,knee,hip,1.06,shoulder,neck,high],
                [.055,.055,.012,-.006,-.035,-.01,-.036,-.042] if male else
                [.035,.035,.007,.002,-.046,-.01,-.043,-.046])
    ty = (y-mid)*(.81+.19*face+.19*leg)
    out = np.stack([tx*(1-arm)+sign*(.22+.91*(ax-arm_center))*arm,
                    ty*(1-arm)+(y-arm_depth)*.91*arm,
                    torso_z*(1-arm)+arm_z*arm],axis=1)
    # Taper from the relaxed elbow to the acromion. Compress the whole
    # shoulder girdle smoothly so the armpit cannot fold over the rib cage.
    lateral = smooth(.05, .235, abs(out[:,0]))
    taper = smooth(1.07, 1.40, out[:,2])
    inset = (.033 if male else .065)*taper + (.006 if male else .016)*(1-taper)
    out[:,0] -= sign*lateral*inset
    out[:,2] -= lateral*taper*(.021 if male else .036)
    # Sculpt a lower trapezius ridge without moving the shoulder sockets.
    lateral = abs(out[:,0])
    ridge = smooth(.026,.080,lateral)*(1-smooth(.085,.181,lateral))
    upper = smooth(1.31,1.445,out[:,2])*(1-smooth(1.485,1.555,out[:,2]))
    out[:,2] -= ridge*upper*(.026 if male else .021)
    out[:,1] *= 1-.095*upper*(1-smooth(.095,.174,lateral))
    # Blend the front of the lower abdomen into the waist without shrinking the seat.
    abdomen = smooth(.88,.99,out[:,2])*(1-smooth(1.0,1.19,out[:,2]))*(1-arm)
    out[:,1] += (.011 if male else .014)*abdomen*smooth(.01,.10,-out[:,1])
    # Ease the transition from the underarm to the ribcage and soften arm bulk.
    out[:,0] *= 1-.035*smooth(.94,1.15,out[:,2])*(1-smooth(1.2,1.36,out[:,2]))*(1-arm)
    out[:,1] *= 1-.075*arm*smooth(.88,1.15,out[:,2])
    # Ease the pinched waist and give the hips and upper legs a rounder outline.
    hip_band = smooth(.54,.83,out[:,2])*(1-smooth(.89,1.06,out[:,2]))
    out[:,0] *= 1+(.029 if male else .073)*hip_band*(1-arm)
    out[:,0] *= 1+.05*smooth(1,1.13,out[:,2])*(1-smooth(1.18,1.30,out[:,2]))*(1-arm)
    # Smooth support windows keep adjacent parts sharing vertices through flexion.
    h = out[:,2]
    legs = (1-smooth(.80,.979,h))*(1-arm)
    head = smooth(1.445,1.545,h)*(1-arm)
    torso = (1-arm-legs-head)*smooth(.934,1.115,h)
    weights = {'head':head,'torso':torso,'pelvis':1-arm-legs-head-torso}
    for side, mask in [('L',x>=0),('R',x<0)]:
        upper = smooth(1.045,1.175,h)
        thigh = smooth(.364,.536,h)
        weights['upperArm'+side] = mask*arm*upper
        weights['forearm'+side] = mask*arm*(1-upper)
        weights['thigh'+side] = mask*legs*thigh
        weights['shin'+side] = mask*legs*(1-thigh)
    return out, np.stack([weights[k] for k in bones],axis=1)

def select(*items):
    bpy.ops.object.select_all(action='DESELECT')
    for item in items:
        item.select_set(True)
    bpy.context.view_layer.objects.active = items[0]

def finish_form(m, male):
    # Front and profile reference sheets normalized to the 1.795 m rig.
    # Replace the detailed face above a continuous neck seam. A rearward
    # occiput and small forward chin give the side view its asymmetric taper.
    import bmesh, math
    bm = bmesh.new()
    bm.from_mesh(m)
    cut = 1.502
    bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
        plane_co=(0,0,cut),plane_no=(0,0,1),clear_outer=True,dist=.00001)
    boundary = {v for e in bm.edges if e.is_boundary for v in e.verts if abs(v.co.z-cut)<.0001}
    ring = sorted(boundary,key=lambda v:math.atan2(v.co.y,v.co.x))
    n = len(ring)
    assert n>12
    # height, transverse radius, sagittal radius and depth centre, in mm
    profile = [(1502,53,56,5),(1525,51,55,3),(1547,51,56,0),(1563,52,59,-2),
               (1575,54,72,-9),(1584,57,86,-12),(1598,62,94,-10),(1620,68,100,-6),
               (1648,74,103,-3),(1680,78,103,0),(1714,78,100,2),(1740,74,94,4),
               (1760,67,85,5),(1778,56,70,6),(1793,43,53,6),(1803,29,36,6),(1808,16,19,6)]
    for row,(z,w,d,mid) in enumerate(profile):
        new = []
        for i in range(n):
            a = 2*math.pi*i/n-math.pi
            jaw = max(0,-math.sin(a))**3 * np.interp(z,[1547,1575,1598,1648],[0,10,14,0])
            xyz = (w*(1.04 if male else 1)*math.cos(a)/1000,
                (mid+d*math.sin(a)-jaw)/1000, z/1000)
            if row==0:
                ring[i].co = xyz
                v = ring[i]
            else:
                v = bm.verts.new(xyz)
            new.append(v)
        if row:
            for i in range(n):
                bm.faces.new((ring[i-1],ring[i],new[i],new[i-1]))
        ring = new
    top = bm.verts.new((0,.006,1.81))
    for i in range(n):
        bm.faces.new((ring[i-1],ring[i],top))
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    # Soften the clavicle and remove the deep anatomical creases of the scan.
    for region, reps in [(lambda v: 1.325<v.z<1.55,14),(lambda v: .92<v.z<1.4 and abs(v.x)<.16,6),
                         (lambda v: 1.50<v.z<1.81,3)]:
        vs = [v for v in bm.verts if region(v.co)]
        for _ in range(reps):
            bmesh.ops.smooth_vert(bm,verts=vs,factor=.5,use_axis_x=True,use_axis_y=True,use_axis_z=True)
    bm.to_mesh(m)
    bm.free()
    m.update()

def build(sex):
    name = 'GEO-body_'+sex+'_realistic'
    body = bpy.data.objects[name]
    body.modifiers[0].levels = 1
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    coords, faces = [], []
    for o in [body]:
        m = o.evaluated_get(dg).data
        transform = body.matrix_world.inverted() @ o.matrix_world
        start = len(coords)
        coords.extend(tuple(transform @ v.co) for v in m.vertices)
        faces.extend(tuple(start+i for i in f.vertices) for f in m.polygons)
    points, weights = fit(np.asarray(coords),sex=='male')
    m = bpy.data.meshes.new(sex)
    m.from_pydata(points.tolist(),[],faces)
    m.update()
    o = bpy.data.objects.new(sex,m)
    bpy.context.scene.collection.objects.link(o)
    for p in m.polygons:
        p.use_smooth = True
    for j,key in enumerate(bones):
        group = o.vertex_groups.new(name=key)
        for i in np.where(weights[:,j]>1e-6)[0]:
            group.add([int(i)],float(weights[i,j]),'REPLACE')
    finish_form(m, sex=='male')
    for v in m.vertices:
        if v.co.z >= 1.502:
            o.vertex_groups['head'].add([v.index],1,'REPLACE')
    for poly in m.polygons:
        poly.use_smooth = True
    select(o)
    bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
    bpy.ops.object.vertex_group_smooth(group_select_mode='ALL', factor=.55, repeat=4)
    bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL',limit=4)
    bpy.ops.object.vertex_group_normalize_all(lock_active=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    rig = bpy.data.objects.new(sex+' Rig',bpy.data.armatures.new(sex+' Rig'))
    bpy.context.scene.collection.objects.link(rig)
    select(rig)
    bpy.ops.object.mode_set(mode='EDIT')
    for key,(a,b,parent) in bones.items():
        bone = rig.data.edit_bones.new(key)
        bone.head, bone.tail = a,b
        if key.startswith(('upperArm', 'forearm')):
            side = 1 if key.endswith('L') else -1
            if key.startswith('upperArm'):
                bone.head.x = side*(.188 if sex=='male' else .161)
                bone.head.z = 1.39 if sex=='male' else 1.38
            else:
                bone.head.x = side*(.214 if sex=='male' else .204)
            bone.tail.x = side*(.214 if sex=='male' else .204)
        if parent:
            bone.parent = rig.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    o.parent = rig
    mat = bpy.data.materials.new('Dove grey')
    mat.diffuse_color = (.48,.48,.48,1)
    mat.roughness = .83
    m.materials.append(mat)
    o.modifiers.new('Skin','ARMATURE').object = rig
    for detail, triangles in [('hero',30000),('standard',9500),('crowd',3000)]:
        copy = o.copy()
        copy.data = m.copy()
        bpy.context.scene.collection.objects.link(copy)
        select(copy)
        dec = copy.modifiers.new('LOD','DECIMATE')
        dec.ratio = triangles/sum(len(p.vertices)-2 for p in m.polygons)
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_move_to_index(modifier=dec.name,index=0)
        bpy.ops.object.modifier_apply(modifier=dec.name)
        bpy.ops.object.vertex_group_limit_total(group_select_mode='ALL',limit=4)
        bpy.ops.object.vertex_group_normalize_all(lock_active=False)
        select(copy,rig)
        bpy.ops.export_scene.gltf(filepath=str(dest/f'{sex}-{detail}.glb'),use_selection=True,
                                  export_format='GLB',export_animations=False,export_texcoords=False,
                                  export_materials='EXPORT',export_extras=False, export_yup=True)
        bpy.data.objects.remove(copy,do_unlink=True)
    rig.location.x = .52 if sex=='male' else -.52
    return rig,o

masters = [build(s) for s in ('male','female')]
for obj in data.objects:
    bpy.data.objects.remove(obj,do_unlink=True)
select(*(o for r,o in masters))
bpy.ops.wm.save_as_mainfile(filepath=str(dest/'Mannequins.blend'),compress=True)
