# Hamlyn 14: reconstructed surface → FEM block

Input is the surface reconstructed from Hamlyn sequence 14, frame 1913. The cropped surface is resampled onto a
15 × 15 grid, placed on top of a block, and closed with side walls and a flat bottom.
Contact surface 36 × 26 mm, 40 mm from the highest point to the bottom.

```bash
pip install -r requirements.txt
python convert.py --observed input/observed_surface.npz --out rebuilt --thickness-mm 40
python verify.py --actual rebuilt
```

| Path | Content |
| --- | --- |
| `input/observed_surface.npz` | camera-frame vertices (m), faces, intrinsics `K`, `valid_mask`, crop path |
| `input/source_frame.jpg`, `stereo_depth_mm.png`, `segformer_mask.png`, `intrinsics.txt` | rectified left frame, 16-bit stereo depth (mm), organ mask, intrinsics |
| `convert.py`, `verify.py` | standalone converter and checker |
| `expected/hamlyn_new_mesh.npz` | FEM top mesh used by the configs (m, 225 vertices) |
| `expected/closed_contact_block_mm.obj` | closed block mesh (mm, 896 triangles) |
| `repository/perception/hamlyn_block.py` | copy of the converter as it lives in `perception/` |
