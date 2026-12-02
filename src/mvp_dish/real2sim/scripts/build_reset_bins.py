"""Build source-specific receptacles for selected video batches."""

import argparse
import json
from pathlib import Path

from bin_geometry import add, box, mat, rounded_floor, rounded_lip, rounded_shell, stage_for

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'archive/assets/legacy_reset_bins'
REGISTRY=Path('/nfs_us/david_chen/yamlab_assets/mvp_dish/real2sim')/'objects/real2sim/legacy_bins_registry.json'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selection',type=Path,default=ROOT/'configs/selection.json')
    parser.add_argument('--append',action='store_true')
    args=parser.parse_args()
    config=json.loads(args.selection.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    registry_path=REGISTRY
    records=(json.loads(registry_path.read_text())['assets'] if args.append and registry_path.exists() else [])
    existing_episodes={record['episode_id'] for record in records}
    if any(episode['id'] in existing_episodes for episode in config['episodes']):
        raise ValueError('bin already exists for one or more selected episodes')
    start=len(records)
    for index,episode in enumerate(config['episodes'],start=start):
        name=f'source_bin_{index+1:02d}'
        dims=episode['bin']['outer_dimensions_m'];w,d,h=dims
        color=episode['bin']['color_rgb']
        stage=stage_for(name)
        shape=episode['bin']['shape']
        # A thin shell at lower alpha vanished under the Isaac video lighting.
        # Keep the tint and a visible rolled edge while showing contents.
        alpha=.86 if 'translucent' in shape else 1.0
        wall=mat(stage,'video_estimated_plastic',color,.30,alpha)
        lip=mat(stage,'lip',tuple(min(1,v*1.13) for v in color),.27,1.0)
        # The shell and rim preserve the open top; there is no collision lid.
        add(stage,'hollow_shell',rounded_shell(w,d,h,.035,.014,wall=.005,floor=.006),wall,collision=True)
        add(stage,'rolled_lip',rounded_lip(w,d,h,.035,.007,.004),lip)
        if 'translucent' in shape:
            # The source tubs show a pigmented base and stronger molded edges.
            # These are visual inserts only; the single hollow shell owns contact.
            base_color=tuple(min(1.0, .45+.55*v) for v in color)
            base=mat(stage,'tinted_base',base_color,.47,1.0)
            add(stage,'tinted_floor',rounded_floor(w-.032,d-.032,.02,.0061),base)
            edge=mat(stage,'molded_edges',tuple(min(1.0,v*1.35) for v in color),.26,1.0)
            for sx in (-1,1):
                for sy in (-1,1):
                    add(stage,f'corner_rib_{sx}_{sy}',
                        box((.003,.003,h-.013),(sx*(w/2-.022),sy*(d/2-.022),h/2)),edge)
            add(stage,'lower_rolled_edge',rounded_lip(w-.018,d-.018,.012,.028,.002,.002),edge)
        if 'ventilated' in shape:
            dark=mat(stage,'vent_shadow',tuple(v*.72 for v in color),.47)
            for j in range(7):
                x=(j-3)*.038
                add(stage,f'floor_slit_{j}',box((.011,d-.065,.001),(x,0,.0068)),dark)
            for j in range(4):
                z=.028+j*.022
                add(stage,f'side_vent_{j}',box((w-.065,.002,.008),(0,d/2-.004,z)),dark)
        stage.GetRootLayer().Save()
        records.append(dict(id=name,usd=str(OUT/(name+'.usd')),episode_id=episode['id'],
            shape=shape,outer_dimensions_m=dims,color_rgb=color,visual_alpha=alpha,
            geometry_status='video-informed dimensions and profile; unmeasured'))
        print(name,shape,dims,flush=True)
    REGISTRY.write_text(json.dumps(dict(assets=records),indent=2)+'\n')

if __name__=='__main__':main()
