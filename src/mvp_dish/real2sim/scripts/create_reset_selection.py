"""Write the reviewed five-episode, twenty-object source selection.

Pixel coordinates refer to 640x480 top-camera frames. Dimensions and physical
properties are provisional priors, not measurements of the filmed instances.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/nfs_us/david_chen/dataset/1013_delivery_variable_dish/place_the_mixed_dishes_into_the_plastic_bin')
EPISODES = [
    ('0197f5af-39da-7ece-814a-3a12e5d875e8', 56, 'green molded tray', [0.32, 0.23, 0.075], [0.07, 0.42, 0.16]),
    ('0197f7b4-abd7-7e21-aa80-64cc3e8ddd4e', 30, 'green molded tray', [0.33, 0.23, 0.075], [0.07, 0.42, 0.16]),
    ('0198111d-561e-7e36-bc24-83f9b7af2e78', 65, 'orange ventilated basket', [0.34, 0.26, 0.13], [0.9, 0.28, 0.04]),
    ('0199d3de-16c4-7671-9e54-37dfb4ba5e5e', 68, 'translucent teal tub', [0.36, 0.25, 0.115], [0.08, 0.45, 0.47]),
    ('0199d4ee-3acb-7f8e-8a29-7bb4d53f5a48', 83, 'translucent amber tub', [0.37, 0.26, 0.12], [0.45, 0.28, 0.2]),
]

# name, episode index, class, material, pixel center/radius, diameter, height
OBJECTS = [
    ('blue_floral_small_bowl',0,'bowl','porcelain',(228,201,27),.092,.043),
    ('cream_blue_round_plate',0,'plate_shallow','porcelain',(299,228,43),.19,.029),
    ('yellow_flower_bowl',0,'bowl','porcelain',(316,302,27),.098,.048),
    ('fruit_graphic_plate',0,'plate_shallow','porcelain',(397,306,43),.19,.030),
    ('pale_yellow_mug',1,'mug','ceramic',(253,144,22),.078,.096),
    ('white_round_bowl',1,'bowl','ceramic',(248,285,27),.106,.050),
    ('olive_translucent_cup',1,'cup','plastic',(415,184,17),.068,.084),
    ('speckled_cream_plate',1,'plate_shallow','ceramic',(463,225,29),.14,.027),
    ('sky_blue_plate',2,'plate_shallow','plastic',(318,268,38),.17,.025),
    ('orange_square_dish',2,'plate_square','plastic',(245,322,43),.16,.026),
    ('taupe_tumbler',2,'cup','ceramic',(359,296,23),.078,.091),
    ('ivory_small_bowl',2,'bowl','ceramic',(401,302,27),.10,.047),
    ('cream_deep_dish',3,'plate_deep','ceramic',(343,273,41),.19,.047),
    ('black_glaze_bowl',3,'bowl','ceramic',(273,298,27),.105,.062),
    ('rose_handle_mug',3,'mug','ceramic',(375,313,22),.082,.088),
    ('blue_ornate_saucer',3,'plate_shallow','porcelain',(418,284,31),.145,.027),
    ('white_square_platter',4,'plate_square','ceramic',(163,139,49),.20,.025),
    ('turquoise_dot_plate',4,'plate_shallow','ceramic',(352,176,36),.17,.030),
    ('red_lettered_plate',4,'plate_shallow','porcelain',(315,240,39),.18,.028),
    ('gold_glaze_bowl',4,'bowl','ceramic',(370,295,28),.112,.057),
]

MATERIALS = {
    'porcelain': dict(density_kg_m3=2400, static_friction=.42, dynamic_friction=.32, restitution=.08, roughness=.20, metallic=0),
    'ceramic': dict(density_kg_m3=2200, static_friction=.52, dynamic_friction=.39, restitution=.07, roughness=.29, metallic=0),
    'plastic': dict(density_kg_m3=1050, static_friction=.58, dynamic_friction=.43, restitution=.16, roughness=.36, metallic=0),
}

def main():
    episodes=[]
    for uid, frame, shape, dims, color in EPISODES:
        episode_id='episode_'+uid
        episodes.append(dict(id=episode_id, frame=frame,
            top_video=str(BASE/episode_id/'top_camera-images-rgb.mp4'),
            bin=dict(shape=shape, outer_dimensions_m=dims, color_rgb=color),
            contact_sheet=f'reports/reset_2026_10_13/{episode_id}_contact.jpg'))
    assets=[]
    for name, ep_index, kind, material, crop, diameter, height in OBJECTS:
        r=crop[2]
        area=3.14159*(diameter/2)**2
        wall=.004 if material=='plastic' else .006
        volume=(area*wall + 3.14159*diameter*height*wall*.55)
        mass=round(volume*MATERIALS[material]['density_kg_m3'],4)
        assets.append(dict(id=name, episode_id=episodes[ep_index]['id'],
            frame=episodes[ep_index]['frame'], class_id=kind, material=material,
            material_inference=dict(confidence='low' if material=='porcelain' else 'medium',
                evidence='visible glaze, color and translucency only; no material measurement'),
            crop_center_px=list(crop[:2]),crop_radius_px=r,
            geometry=dict(diameter_m=diameter,height_m=height,wall_m=wall,
                          diameter_fit_bounds_m=[round(diameter*.85,4),round(diameter*1.15,4)],
                          height_fit_bounds_m=[round(height*.70,4),round(height*1.30,4)],
                          provenance='video silhouette; metric scale and profile estimated'),
            physics=dict(mass_kg=mass, source='material-density geometric prior; unmeasured',
                         mass_fit_bounds_kg=[round(mass*.5,4),round(mass*2,4)],
                         contact='material-family prior; unmeasured',
                         contact_fit_bounds=dict(static_friction=[.2,1.2],dynamic_friction=[.15,1.0],
                                                 restitution=[0,.35])),
            appearance=dict(texture_source='top-camera pixels at specified frame',
                            side_color_source='visible rim median')))
    out=ROOT/'configs/selection.json'
    out.write_text(json.dumps(dict(episodes=episodes,materials=MATERIALS,assets=assets),indent=2)+'\n')
    print(out, len(assets))

if __name__=='__main__': main()
