"""Build visual-only tabletop and wall overlays from episode metadata and pixels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

ASSET_ROOT=Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim')
OUT=ASSET_ROOT/'backgrounds/video_derived'


def material(stage,name,color,texture=None):
    mat=UsdShade.Material.Define(stage,f'/Background/Looks/{name}')
    shader=UsdShade.Shader.Define(stage,f'/Background/Looks/{name}/PBR')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.84)
    if texture:
        uv=UsdShade.Shader.Define(stage,f'/Background/Looks/{name}/uv')
        uv.CreateIdAttr('UsdPrimvarReader_float2')
        uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        image=UsdShade.Shader.Define(stage,f'/Background/Looks/{name}/image')
        image.CreateIdAttr('UsdUVTexture')
        image.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        image.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
        image.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
        shader.GetInput('diffuseColor').ConnectToSource(image.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    return mat


def panel(stage,name,points,mat):
    mesh=UsdGeom.Mesh.Define(stage,f'/Background/{name}')
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    uv=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
    uv.Set([Gf.Vec2f(0,0),Gf.Vec2f(1,0),Gf.Vec2f(1,1),Gf.Vec2f(0,1)])
    mesh.CreateExtentAttr([Gf.Vec3f(*(min(p[i] for p in points) for i in range(3))),
                           Gf.Vec3f(*(max(p[i] for p in points) for i in range(3)))])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selection',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.selection.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for episode in config['episodes']:
        ident=episode['id'].removeprefix('episode_')
        evidence=episode['background']
        cap=cv2.VideoCapture(episode['top_video']);cap.set(cv2.CAP_PROP_POS_FRAMES,episode['frame'])
        ok,frame=cap.read();cap.release()
        if not ok:raise RuntimeError(episode['top_video'])
        tx0,ty0,tx1,ty1=evidence['table_crop_xyxy']
        wx0,wy0,wx1,wy1=evidence['wall_crop_xyxy']
        table=cv2.cvtColor(frame[ty0:ty1,tx0:tx1],cv2.COLOR_BGR2RGB)
        wall=cv2.cvtColor(frame[wy0:wy1,wx0:wx1],cv2.COLOR_BGR2RGB)
        table_rgb=np.median(table.reshape(-1,3),axis=0)/255
        wall_rgb=np.median(wall.reshape(-1,3),axis=0)/255
        # Mirror-tiling avoids hard seams while retaining only observed pixels.
        enlarged=cv2.resize(table,(512,512),interpolation=cv2.INTER_CUBIC)
        tile=np.concatenate((enlarged,enlarged[:,::-1]),axis=1)
        tile=np.concatenate((tile,tile[::-1]),axis=0)
        repeats=(int(np.ceil(768/tile.shape[0])),int(np.ceil(768/tile.shape[1])),1)
        tabletop=np.tile(tile,repeats)[:768,:768]
        tex=OUT/(ident+'_table.png')
        Image.fromarray(tabletop).save(tex)
        stage=Usd.Stage.CreateNew(str(OUT/(ident+'.usd')))
        root=UsdGeom.Xform.Define(stage,'/Background');stage.SetDefaultPrim(root.GetPrim())
        table_mat=material(stage,'source_table',(1,1,1),tex.name)
        wall_mat=material(stage,'source_white_walls',tuple(float(c) for c in wall_rgb))
        panel(stage,'table_surface',[(.31,-.56,.7521),(1.035,-.56,.7521),(1.035,.56,.7521),(.31,.56,.7521)],table_mat)
        panel(stage,'back_wall',[(1.043,-.624,.755),(1.043,.624,.755),(1.043,.624,1.75),(1.043,-.624,1.75)],wall_mat)
        panel(stage,'left_wall',[(.3,.623,.755),(1.043,.623,.755),(1.043,.623,1.75),(.3,.623,1.75)],wall_mat)
        panel(stage,'right_wall',[(.3,-.623,.755),(1.043,-.623,.755),(1.043,-.623,1.75),(.3,-.623,1.75)],wall_mat)
        stage.GetRootLayer().Save()
        records.append(dict(episode_id=episode['id'],usd=str((OUT/(ident+'.usd')).relative_to(ASSET_ROOT)),
            table_texture=str(tex.relative_to(ASSET_ROOT)),tabletop_metadata=evidence['tabletop_metadata'],
            walls_metadata=evidence['walls_metadata'],sampled_table_rgb=[round(float(v),3) for v in table_rgb],
            sampled_wall_rgb=[round(float(v),3) for v in wall_rgb],
            table_crop_xyxy=evidence['table_crop_xyxy'],wall_crop_xyxy=evidence['wall_crop_xyxy'],
            status='visual-only source pixel estimate; workstation physics unchanged'))
        print(episode['id'],evidence['tabletop_metadata'],flush=True)
    batch='batch_01' if args.selection.stem=='selection' else 'batch_02'
    (OUT/f'registry_{batch}.json').write_text(json.dumps(dict(backgrounds=records),indent=2)+'\n')
    merged=[]
    for name in ('batch_01','batch_02'):
        path=OUT/f'registry_{name}.json'
        if path.exists():merged.extend(json.loads(path.read_text())['backgrounds'])
    (OUT/'registry.json').write_text(json.dumps(dict(backgrounds=merged),indent=2)+'\n')


if __name__=='__main__':main()
