"""Compile selected real-video object pixels to textured dynamic USDs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from vessel_geometry import mesh, profile, add_initial_physics

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'configs/selection.json'
ASSET_ROOT=Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim')
OUT=ASSET_ROOT/'objects/real2sim'

def asset_class(name):
    if 'mug' in name:return 'mugs'
    if 'tumbler' in name:return 'tumblers'
    if 'cup' in name:return 'cups'
    if 'bowl' in name:return 'bowls'
    return 'dishes'

def material(stage, name, color, roughness, opacity=1):
    p='/Asset/Looks/'+name
    m=UsdShade.Material.Define(stage,p)
    s=UsdShade.Shader.Define(stage,p+'/PBR')
    s.CreateIdAttr('UsdPreviewSurface')
    s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    s.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0)
    s.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface')
    return m,s

def add_handle(stage, radius, height, side, physics_material):
    """Video-informed mug handle; swept round loop with segment contacts."""
    import math
    segments=18
    tube=.006
    major=.024
    center_x=radius+.014
    center_z=height*.59
    verts=[]
    for i in range(segments):
        a=2*math.pi*i/segments
        x=center_x+major*math.cos(a)
        z=center_z+major*math.sin(a)
        for j in range(8):
            b=2*math.pi*j/8
            verts.append(Gf.Vec3f(x+tube*math.cos(b)*math.cos(a),
                                   tube*math.sin(b),
                                   z+tube*math.cos(b)*math.sin(a)))
    counts=[];indices=[]
    for i in range(segments):
        for j in range(8):
            a=i*8+j;b=i*8+(j+1)%8;c=((i+1)%segments)*8+(j+1)%8;d=((i+1)%segments)*8+j
            counts.append(4);indices.extend((a,b,c,d))
    handle=UsdGeom.Mesh.Define(stage,'/Asset/mug_handle')
    handle.CreatePointsAttr(verts);handle.CreateFaceVertexCountsAttr(counts)
    handle.CreateFaceVertexIndicesAttr(indices)
    handle.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    handle.CreateDoubleSidedAttr(True)
    handle.CreateExtentAttr([Gf.Vec3f(*(min(v[k] for v in verts) for k in range(3))),
                             Gf.Vec3f(*(max(v[k] for v in verts) for k in range(3)))])
    UsdShade.MaterialBindingAPI(handle.GetPrim()).Bind(side)
    for i in range(segments):
        points=[verts[i*8+j] for j in range(8)]+[verts[((i+1)%segments)*8+j] for j in range(8)]
        coll=UsdGeom.Mesh.Define(stage,f'/Asset/Collisions/handle_{i}')
        coll.CreatePointsAttr(points)
        coll.CreateFaceVertexCountsAttr([4]*10)
        faces=[]
        for j in range(8):faces.extend((j,(j+1)%8,8+(j+1)%8,8+j))
        faces.extend(range(8));faces.extend(range(8,16))
        coll.CreateFaceVertexIndicesAttr(faces)
        coll.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        coll.CreatePurposeAttr(UsdGeom.Tokens.guide)
        coll.CreateExtentAttr([Gf.Vec3f(*(min(v[k] for v in points) for k in range(3))),
                               Gf.Vec3f(*(max(v[k] for v in points) for k in range(3)))])
        UsdPhysics.CollisionAPI.Apply(coll.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(coll.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(coll.GetPrim()).Bind(physics_material,materialPurpose='physics')
    return segments

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selection',type=Path,default=SOURCE)
    parser.add_argument('--append',action='store_true')
    parser.add_argument('--replace',action='store_true',help='replace these IDs in the cumulative registry')
    args=parser.parse_args()
    config=json.loads(args.selection.read_text())
    classes=json.loads((ROOT/'configs/asset_classes.json').read_text())['classes']
    videos={e['id']:e['top_video'] for e in config['episodes']}
    OUT.mkdir(parents=True,exist_ok=True)
    registry_path=OUT/'registry.json'
    records=(json.loads(registry_path.read_text())['assets'] if args.append and registry_path.exists() else [])
    if args.replace:
        replace_ids={a['id'] for a in config['assets']}
        records=[record for record in records if record['name'] not in replace_ids]
    existing={record['name'] for record in records}
    for a in config['assets']:
        if a['id'] in existing:
            raise ValueError(f'duplicate asset ID: {a["id"]}')
        class_record=classes[a['class_id']]
        for axis,field in (('diameter','diameter_m'),('height','height_m')):
            low,high=class_record['dimensions_m'][axis]
            if not low<=a['geometry'][field]<=high:
                raise ValueError(f'{a["id"]} {axis} outside class bounds')
        video=videos[a['episode_id']]
        cap=cv2.VideoCapture(video);cap.set(cv2.CAP_PROP_POS_FRAMES,a['frame'])
        ok,frame=cap.read();cap.release()
        if not ok: raise RuntimeError(f'cannot read {video} frame {a["frame"]}')
        x,y=a['crop_center_px'];r=a['crop_radius_px']
        crop=frame[y-r:y+r,x-r:x+r]
        if crop.shape[:2]!=(2*r,2*r): raise RuntimeError(a['id']+' crop outside frame')
        rgb=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
        yy,xx=np.mgrid[:2*r,:2*r]
        radial=np.sqrt((xx-r+.5)**2+(yy-r+.5)**2)/r
        rim=np.median(rgb[(radial>.68)&(radial<.82)],axis=0)
        if not a.get('appearance',{}).get('dark_object',False) and a['id']!='black_glaze_bowl':
            # Remove gripper/table regions connected to the square crop border.
            # Interior decoration is retained even when it is dark.
            luma=rgb.mean(axis=2)
            dark=np.uint8((luma<120)&(radial>.50))
            components,labels,stats,_=cv2.connectedComponentsWithStats(dark,8)
            mask=np.zeros_like(dark)
            for component in range(1,components):
                x0,y0,w0,h0,_=stats[component]
                if x0<=1 or y0<=1 or x0+w0>=2*r-1 or y0+h0>=2*r-1:
                    mask[labels==component]=255
            if mask.any():rgb=cv2.inpaint(rgb,mask,5,cv2.INPAINT_TELEA)
        if a['id']=='blue_floral_small_bowl':
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
            cloth=np.uint8((hsv[:,:,0]>35)&(hsv[:,:,0]<95)&
                           (hsv[:,:,1]>65)&(radial>.53))*255
            if cloth.any():rgb=cv2.inpaint(rgb,cloth,4,cv2.INPAINT_TELEA)
        if a['id']=='pale_yellow_mug':
            hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
            notebook=np.uint8((hsv[:,:,0]<28)&(hsv[:,:,1]>110)&
                              (radial>.38))*255
            if notebook.any():rgb=cv2.inpaint(rgb,notebook,5,cv2.INPAINT_TELEA)
        if a['id']=='white_square_platter':
            # The source square is a diamond in the overhead image. Rebuild its
            # axis-aligned glaze and gold edge from observed central/border colors
            # rather than projecting the photographed table into its corners.
            center=np.median(rgb[r//2:3*r//2,r//2:3*r//2].reshape(-1,3),axis=0)
            edge=np.array([184,164,111],dtype=np.uint8)
            rgb=np.empty_like(rgb);rgb[:]=np.uint8(center)
            cv2.rectangle(rgb,(2,2),(2*r-3,2*r-3),tuple(int(v) for v in edge),3)
            rgb=cv2.GaussianBlur(rgb,(3,3),.6)
            rim=edge
        if a['id']=='turquoise_dot_plate':
            rim=np.median(rgb[(radial>.58)&(radial<.70)],axis=0)
        if a['id']=='black_marble_yellow_plate':
            # The source white bowl occludes the upper half. Reflect only the
            # visible lower-half glaze; do not bake the occluder into the plate.
            rgb[:r]=rgb[r:][::-1]
            rim=np.median(rgb[(radial>.68)&(radial<.82)],axis=0)
        # The crop corners belong to the table, not the filmed object.
        # Keep all visible interior pixels and extend the observed rim only.
        if a['class_id']=='plate_square':
            square=np.maximum(abs(xx-r+.5),abs(yy-r+.5))/r
            cutoff=.86 if a['id']=='orange_square_dish' else .90
            alpha=np.clip((square-cutoff)/.09,0,1)[...,None]
        else:
            cutoff=.74 if a['id'] in {'turquoise_dot_plate','pale_yellow_mug'} else .82
            alpha=np.clip((radial-cutoff)/.11,0,1)[...,None]
        rgb=np.uint8(np.clip(rgb*(1-alpha)+rim*alpha,0,255))
        asset_dir=OUT/asset_class(a['id'])/a['id']
        (asset_dir/'textures').mkdir(parents=True,exist_ok=True)
        texture=asset_dir/'textures'/(a['id']+'.png')
        Image.fromarray(rgb).resize((512,512),Image.Resampling.LANCZOS).save(texture)
        usd=asset_dir/'asset.usd'
        stage=Usd.Stage.CreateNew(str(usd))
        root=UsdGeom.Xform.Define(stage,'/Asset');stage.SetDefaultPrim(root.GetPrim())
        mat=config['materials'][a['material']]
        top,shader=material(stage,'video_surface',(1,1,1),mat['roughness'])
        uv=UsdShade.Shader.Define(stage,'/Asset/Looks/video_surface/uv')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        tex=UsdShade.Shader.Define(stage,'/Asset/Looks/video_surface/texture')
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('textures/'+a['id']+'.png'))
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(),'rgb')
        side_color=tuple(float(v)/255 for v in rim)
        if a['id']=='olive_translucent_cup':side_color=(.43,.58,.46)
        side,_=material(stage,'estimated_side',side_color,mat['roughness'])
        spec=dict(name=a['id'],kind=class_record['profile_kind'],diameter=a['geometry']['diameter_m'],
                  height=a['geometry']['height_m'],record={'geometry':{'wall_thickness':{'value':a['geometry']['wall_m']}},
                  'physics':{'status':'provisional','mass':{'value':a['physics']['mass_kg']},
                             'collision':{'status':'generated'}}})
        radius=spec['diameter']/2
        inner=mesh(stage,'/Asset/video_visible_surface',profile(spec),radius,textured=True,kind=spec['kind'])
        UsdShade.MaterialBindingAPI.Apply(inner.GetPrim()).Bind(top)
        outer=[(1,spec['height']),(.99,.70*spec['height']),
               ((.92 if spec['kind']=='cup' else .88),0)]
        shell=mesh(stage,'/Asset/estimated_outer_wall',outer,radius,kind=spec['kind'])
        UsdShade.MaterialBindingAPI.Apply(shell.GetPrim()).Bind(side)
        count=add_initial_physics(stage,root,spec,mat)
        if a['class_id']=='mug':
            physics_material=UsdShade.Material.Get(stage,'/Asset/Looks/initial_physics')
            count+=add_handle(stage,radius,spec['height'],side,physics_material)
        root.GetPrim().CreateAttribute('real2sim:source',Sdf.ValueTypeNames.String).Set(video+f'#frame={a["frame"]}')
        root.GetPrim().CreateAttribute('real2sim:geometryStatus',Sdf.ValueTypeNames.String).Set('video silhouette; metric depth estimated')
        root.GetPrim().CreateAttribute('real2sim:physicsStatus',Sdf.ValueTypeNames.String).Set('provisional unmeasured prior')
        stage.GetRootLayer().Save()
        records.append(dict(name=a['id'],usd=str(usd.relative_to(ASSET_ROOT)),
            texture=str(texture.relative_to(ASSET_ROOT)),source_video=video,episode_id=a['episode_id'],
            source_frame=a['frame'],crop_center_px=a['crop_center_px'],crop_radius_px=r,
            class_id=a['class_id'],material_id=a['material'],object_type=spec['kind'],
            nominal_diameter_m=spec['diameter'],nominal_height_m=spec['height'],
            bounds_m=[[-radius*(1.12 if spec['kind']=='plate_square' else 1),
                        -radius*(1.12 if spec['kind']=='plate_square' else 1),0],
                       [radius*(1.12 if spec['kind']=='plate_square' else 1),
                        radius*(1.12 if spec['kind']=='plate_square' else 1),spec['height']]],
            initial_mass_kg=a['physics']['mass_kg'],initial_physics_material={k:mat[k] for k in
              ('density_kg_m3','static_friction','dynamic_friction','restitution')},
            collision_components=count,geometry_measured=False,collision_validated=False,
            release_status='provisional'))
        print(a['id'],flush=True)
    (OUT/'registry.json').write_text(json.dumps(dict(status='provisional video-derived assets',assets=records),indent=2)+'\n')
    assert len(records)>=20

if __name__=='__main__':main()
