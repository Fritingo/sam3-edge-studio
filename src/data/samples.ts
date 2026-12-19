import deskImg from '../assets/images/sample_desk_objects_1797695110400.jpg';
import streetImg from '../assets/images/sample_street_scene_1797695109856.jpg';
import fruitImg from '../assets/images/sample_fruit_table_1797695111637.jpg';
import type { SampleImageItem } from '../core/types';

export const SAMPLE_IMAGES: SampleImageItem[] = [
  {
    id: 'sample-desk',
    fileName: 'desk_workspace_01.jpg',
    displayName: '桌面物件',
    defaultPrompt: 'coffee mug',
    src: deskImg,
    width: 1200,
    height: 896,
    source: 'sample',
  },
  {
    id: 'sample-street',
    fileName: 'urban_street_02.jpg',
    displayName: '街景交通',
    defaultPrompt: 'bicycle',
    src: streetImg,
    width: 1200,
    height: 896,
    source: 'sample',
  },
  {
    id: 'sample-fruit',
    fileName: 'tabletop_fruit_03.jpg',
    displayName: '水果器皿',
    defaultPrompt: 'apple',
    src: fruitImg,
    width: 1200,
    height: 896,
    source: 'sample',
  },
];
