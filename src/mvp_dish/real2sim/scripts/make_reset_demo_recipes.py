"""Generate reproducible contact-only IK scenes covering every new object."""

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CONFIG=json.loads((ROOT/'configs/selection.json').read_text())
GROUPS=[
    ['cream_blue_round_plate','fruit_graphic_plate','yellow_flower_bowl','blue_floral_small_bowl'],
    ['speckled_cream_plate','white_round_bowl','pale_yellow_mug','olive_translucent_cup'],
    ['sky_blue_plate','orange_square_dish','ivory_small_bowl','taupe_tumbler'],
    ['cream_deep_dish','blue_ornate_saucer','black_glaze_bowl','rose_handle_mug'],
    ['white_square_platter','red_lettered_plate','turquoise_dot_plate','gold_glaze_bowl'],
]
POSITIONS=[[.49,.32],[.49,-.32],[.72,.38],[.72,-.38]]
TARGET_OFFSETS=[[-.035,-.018],[.035,.018],[-.025,.025],[.025,-.025]]

def main():
    index={a['id']:a for a in CONFIG['assets']}
    names=set()
    for ep_index,group in enumerate(GROUPS):
        e=CONFIG['episodes'][ep_index]
        bin_xy=[.77,0]
        objects=[]
        for j,name in enumerate(group):
            a=index[name];kind=a['class_id'];radius=a['geometry']['diameter_m']/2
            is_plate=kind.startswith('plate')
            footprint=radius*(1.12 if kind=='plate_square' else 1.0)*1.05
            half_x=e['bin']['outer_dimensions_m'][0]/2
            half_y=e['bin']['outer_dimensions_m'][1]/2
            desired=TARGET_OFFSETS[j]
            target=[bin_xy[0]+max(-max(0,half_x-footprint-.016),
                                 min(max(0,half_x-footprint-.016),desired[0])),
                    max(-max(0,half_y-footprint-.016),
                        min(max(0,half_y-footprint-.016),desired[1]))]
            offset=([-.055,.055] if is_plate else [-.035,.025])
            if kind in ('cup','mug'):offset=[-.025,.025]
            objects.append(dict(asset=name,arm='left' if j%2==0 else 'right',
                object_xy_m=POSITIONS[j],
                target_xy_m=target,
                grasp_style='inner_outer_rim',grasp_offset_xy_m=offset,
                grasp_height_fraction=.78 if not is_plate else .82,
                grasp_pad_z_offset_m=-.008 if is_plate else 0,
                lift_height_extra_m=.24,smooth_lift=True,smooth_carry=True,
                hold_steps=120 if is_plate else 80,
                carry_steps=360 if is_plate else 300,
                require_rim_clearance_before_carry=True))
            names.add(name)
        recipe=dict(name=f'complex_{ep_index+1:02d}_source_episode',
            source_episode=e['id'],bin_asset=f'source_bin_{ep_index+1:02d}',
            bin_xy_m=bin_xy,bin_dimensions_m=e['bin']['outer_dimensions_m'],
            gripper_pad_friction=1.6,require_both_arms=True,objects=objects)
        path=ROOT/f'configs/complex_{ep_index+1:02d}.json'
        path.write_text(json.dumps(recipe,indent=2)+'\n')
        print(path)
    assert names==set(index),sorted(set(index)-names)

if __name__=='__main__':main()
