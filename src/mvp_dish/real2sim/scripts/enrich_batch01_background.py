"""Add source station evidence to the first transfer without changing objects."""

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CROPS=[
    [220,315,265,344], [427,141,485,177], [355,320,403,352],
    [365,318,407,345], [240,140,298,178],
]


def main():
    path=ROOT/'configs/selection.json'
    config=json.loads(path.read_text())
    for episode,crop in zip(config['episodes'],CROPS):
        source=Path(episode['top_video']).parent
        metadata_path=source/'metadata.json'
        attributes=json.loads(metadata_path.read_text())['attributes']
        episode['metadata']=str(metadata_path)
        episode['background']=dict(walls_metadata=attributes['walls'],
            tabletop_metadata=attributes['manipulation_surface'],table_crop_xyxy=crop,
            wall_crop_xyxy=[280,25,355,90],
            source='episode metadata plus visible top-camera pixels')
    path.write_text(json.dumps(config,indent=2)+'\n')
    print('enriched',len(config['episodes']))


if __name__=='__main__':main()
