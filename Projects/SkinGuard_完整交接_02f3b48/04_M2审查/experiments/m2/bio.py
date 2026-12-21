import sys,hashlib
from pathlib import Path
sys.path.insert(0,"SkinGuard/scripts/film4")
import embed4 as bio
bio.WEIGHT=Path("../architecture-replay/.runtime/biomed.bin")
bio.WORK=Path("replay/.runtime/phase11")
bio.STUDIO=Path("m2/bio")
bio.sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bio.build()
