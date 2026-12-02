"""Second cumulative five-episode transfer, including station appearance evidence."""

import json
from pathlib import Path

from create_reset_selection import BASE, MATERIALS

ROOT = Path(__file__).resolve().parents[1]
EPISODES = [
    # ID, source bin, estimated dimensions and color, metadata tabletop class, clean table crop
    ('0197f538-cd15-7182-846a-8817190d5f7b','white molded tub',[.35,.25,.12],[.83,.88,.84],'Teal-brown marble veining',[260,315,330,350]),
    ('0197f8c5-70d0-7498-b3dd-e1841e4448db','white translucent tub',[.34,.25,.12],[.81,.87,.84],'light blue',[315,315,365,344]),
    ('01980fd8-cfd5-7b16-b995-feedbacf302b','orange ventilated basket',[.33,.26,.13],[.83,.31,.05],'red wooden',[321,326,371,349]),
    ('01981107-b4d8-72ce-9ec6-3bd5cc00f3f5','red molded tray',[.35,.24,.09],[.85,.08,.04],'Black base with white veins',[408,149,452,207]),
    ('01981217-c61d-7b72-99f9-a360a6834e2e','orange ventilated basket',[.34,.26,.13],[.88,.38,.05],'Qingshan Stone pattern',[402,148,449,192]),
]
# ID, episode index, class, material estimate, top-image crop (x,y,r), dimensions (m)
OBJECTS = [
    ('marble_gold_saucer',0,'plate_shallow','ceramic',(307,198,24),.12,.023),
    ('marble_grey_bowl',0,'bowl','ceramic',(356,230,24),.10,.048),
    ('marble_white_rim_plate',0,'plate_shallow','porcelain',(293,274,38),.18,.029),
    ('marble_white_bowl',0,'bowl','porcelain',(354,286,23),.10,.048),
    ('blue_table_cobalt_bowl',1,'bowl','ceramic',(323,210,27),.105,.054),
    ('blue_table_floral_plate',1,'plate_shallow','ceramic',(402,188,32),.16,.028),
    ('blue_table_white_mug',1,'mug','ceramic',(387,236,20),.078,.091),
    ('blue_table_cream_bowl',1,'bowl','ceramic',(450,288,29),.13,.056),
    ('wood_lime_plate',2,'plate_shallow','plastic',(257,175,30),.15,.026),
    ('wood_white_mug',2,'mug','ceramic',(291,185,20),.08,.088),
    ('wood_teal_bowl',2,'bowl','ceramic',(253,285,25),.10,.055),
    ('wood_umber_mug',2,'mug','ceramic',(293,284,21),.082,.091),
    ('black_marble_yellow_plate',3,'plate_shallow','ceramic',(286,321,27),.14,.027),
    ('black_marble_white_bowl',3,'bowl','porcelain',(299,293,27),.11,.052),
    ('black_marble_pink_plate',3,'plate_shallow','ceramic',(367,307,43),.19,.031),
    ('black_marble_teal_leaf_plate',3,'plate_shallow','ceramic',(463,302,38),.17,.031),
    ('stone_blue_plate',4,'plate_shallow','ceramic',(341,320,42),.18,.032),
    ('stone_orange_bowl',4,'bowl','ceramic',(246,279,22),.086,.048),
    ('stone_white_square_dish',4,'plate_square','ceramic',(266,328,23),.12,.025),
    ('stone_black_bowl',4,'bowl','ceramic',(430,275,26),.105,.058),
]


def main():
    episodes=[]
    for uid,shape,dims,color,surface,crop in EPISODES:
        ep='episode_'+uid
        metadata=json.loads((BASE/ep/'metadata.json').read_text())
        observed=metadata.get('attributes',{})
        if observed.get('manipulation_surface') != surface:
            raise ValueError(f'{ep}: tabletop metadata mismatch')
        if observed.get('walls') != 'white':
            raise ValueError(f'{ep}: unexpected wall metadata')
        episodes.append(dict(id=ep,frame=60,top_video=str(BASE/ep/'top_camera-images-rgb.mp4'),
            metadata=str(BASE/ep/'metadata.json'),bin=dict(shape=shape,outer_dimensions_m=dims,color_rgb=color),
            background=dict(walls_metadata=observed['walls'],tabletop_metadata=surface,
                table_crop_xyxy=crop,wall_crop_xyxy=[280,25,355,90],
                source='episode metadata plus visible top-camera pixels')))
    assets=[]
    for name,index,kind,material,(x,y,r),diameter,height in OBJECTS:
        mat=MATERIALS[material];wall=.004 if material=='plastic' else .006
        volume=3.14159*(diameter/2)**2*wall+3.14159*diameter*height*wall*.55
        mass=round(volume*mat['density_kg_m3'],4)
        assets.append(dict(id=name,episode_id=episodes[index]['id'],frame=60,class_id=kind,
            material=material,material_inference=dict(confidence='low',evidence='visible surface only'),
            crop_center_px=[x,y],crop_radius_px=r,
            geometry=dict(diameter_m=diameter,height_m=height,wall_m=wall,
                diameter_fit_bounds_m=[round(diameter*.85,4),round(diameter*1.15,4)],
                height_fit_bounds_m=[round(height*.7,4),round(height*1.3,4)],
                provenance='video silhouette; metric scale and profile estimated'),
            physics=dict(mass_kg=mass,source='material-density geometry prior; unmeasured',
                mass_fit_bounds_kg=[round(mass*.5,4),round(mass*2,4)],
                contact='material-family prior; unmeasured',
                contact_fit_bounds=dict(static_friction=[.2,1.2],dynamic_friction=[.15,1.0],restitution=[0,.35])),
            appearance=dict(texture_source='top-camera pixels at specified frame',
                side_color_source='visible rim median',dark_object=name=='stone_black_bowl')))
    path=ROOT/'configs/selection_batch_02.json'
    path.write_text(json.dumps(dict(batch='cumulative_02',episodes=episodes,materials=MATERIALS,assets=assets),indent=2)+'\n')
    print(path,len(assets))


if __name__=='__main__':main()
