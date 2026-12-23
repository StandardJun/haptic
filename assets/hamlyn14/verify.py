"""Compare rebuilt outputs with the reference and verify the closed shell."""
import argparse
from pathlib import Path
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actual", type=Path, default=Path("rebuilt"))
    parser.add_argument("--reference", type=Path, default=Path("expected"))
    args=parser.parse_args()
    with np.load(args.actual/"hamlyn_new_mesh.npz",allow_pickle=False) as new, np.load(
         args.reference/"hamlyn_new_mesh.npz",allow_pickle=False) as expected:
        for key in ("vertices","faces","normals"):
            np.testing.assert_array_equal(new[key],expected[key])
        assert len(new["vertices"])==225
    actual_obj=args.actual/"closed_contact_block_mm.obj"
    assert actual_obj.read_bytes()==(args.reference/"closed_contact_block_mm.obj").read_bytes()
    faces=np.asarray([[int(i)-1 for i in row.split()[1:]]
                      for row in actual_obj.read_text(encoding="ascii").splitlines() if row.startswith("f ")])
    directed=np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _, ids, counts=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    orientation=np.bincount(ids.ravel(),weights=np.where(directed[:,0]<directed[:,1],1,-1))
    assert (counts==2).all() and (orientation==0).all() and len(faces)==896
    print("Matches 225 contact-surface vertices and 896 closed-shell faces.")

if __name__=="__main__":
    main()
