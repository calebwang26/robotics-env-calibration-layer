# Answer-key datasets: what is really in them

Tracker item B12. Checked on 2026-12-19 & 2026-12-20.

An **answer key** is a number somebody measured on a real object (a mass read off a scale, a friction coefficient from a force gauge) that we can score our estimates against. The owner's rule is that every right answer must be measured ground truth, taken from online datasets, never hand-weighed by us & never a label produced by another model.

This page records, for each candidate, what could be established **from the primary source**: the project page, the paper, the repository, & above all the files themselves. Anything that could not be checked that way is marked **(unverified)**. "Label files" means the small files that hold the numbers, as opposed to the images & videos.

How to read the verdicts:

- **Usable now**: labels downloaded, inspected, & a loader with tests is in `physest/datasets/`.
- **Usable with effort**: real measured data exists but something stands between us & it (a 13 GB archive, a paywalled method description, a table in a PDF).
- **Unusable**: not released, dead links, or labels that are not measurements.

## Summary

| Dataset | Answer key for | Measured or derived | Size of the set | Download today | Labels / total size | Licence | Verdict | Loader |
|---|---|---|---|---|---|---|---|---|
| IDPP real friction (found during this task) | friction: object sliding on a surface | measured, kinetic, spring dynamometer | 28 object-surface pairs, 105 labelled clips (69 with a released video) | yes, Hugging Face | 7 KB / 0.3 GB (real friction clips, absolute-value zips) | Apache-2.0 on the dataset card; CC BY 4.0 in the paper | **usable now**, best friction match | `idpp.py` |
| NeRF2Physics real set | friction (6 points); Shore hardness (31 points) | measured, kinetic, against felt | 13 scenes, 6 friction numbers | yes, Box | 2 KB / 0.67 GB | none stated (code is MIT) | **usable now**, too small to be a benchmark | `nerf2physics.py` |
| SMDRA | friction by material | measured by the authors' device; method unverified | 8 materials x 68 layouts = 544 values | yes, GitHub | 2.4 MB / 115 MB (229 MB cloned) | MIT | **usable now** for ranking materials; absolute values unverified | `smdra.py` |
| XDen-1K | com_x / com_y; mass | **derived** from 2-view X-ray reconstruction | 882 objects released (paper: 1,000); 828 pass our scale check | yes, Hugging Face | 0.6 GB (density points) / 16.1 GB | CC BY 4.0 | **usable now**, but derived, not measured | `xden1k.py` |
| Physics 101 (found during this task) | mass; volume, so density | measured, method not stated | 101 objects, 3,038 video takes | yes, MIT server | 3 KB / 4.8 GB | none stated | **usable now** | `phys101.py` |
| VisPhysQuant | mass | measured on a scale; some are manufacturer figures | 221 objects released (paper: about 300) | yes, Google Drive | 0.4 MB / 13 GB | none stated | **usable now** for labels; images need the 13 GB zip | `visphysquant.py` |
| YCB object set | mass; rough dimensions | measured, method not stated | 73 single-mass rows of 77 | yes (table in the paper PDF; scans on S3) | 3.2 MB PDF / scans are per object | CC BY 4.0 (data set) | **usable with effort** (PDF table) | `ycb.py` |
| MIT Push | pushing trajectories for Part A; object mass | measured (Vicon, force sensor) | 11 objects, 4 surfaces | **no**: every Dropbox link fails | unknown | none stated | **unusable today** | none; format described below |
| Omnipush | pushing trajectories for Part A; mass distribution | measured (Vicon), mass from piece weights | 250 objects | **no**: FTP server unreachable; the page says the data was lost in a 2021 hack & the backup failed | unknown | CC BY 4.0 | **unusable**, probably permanently | none; format described below |
| IPE-Real | friction, density | measured (tilt angle, scale) | 364 clips | **no**: "coming soon" | not released | not stated | **unusable today**; check again later | none |
| PhysAssets (PhysGM) | nothing we need | **model-generated** (Qwen3-VL) | 20,000+ assets released | yes, Hugging Face, 72 GB | n/a | ODC-By | **unusable**: not measured, & no mass, friction or center of mass | none |

Answers by parameter:

- **Friction.** IDPP is the only set where a whole object slides on a flat surface & the kinetic coefficient was measured directly. It has 28 pairs. NeRF2Physics adds 6 numbers against felt. SMDRA adds 8 materials against an unknown probe. That is the whole measured-friction supply we could find & download; it is thin, & every friction result we report should say how thin.
- **Center of mass.** Nothing public is directly measured. XDen-1K is the only source, & it is a reconstruction (see its section). Use it, & call it "X-ray-derived" every time.
- **Mass.** Three scale-measured sets (Physics 101, VisPhysQuant, YCB) plus ABO-500, which is already in the repo & is seller-entered. Together 395 objects with measured mass (101 + 221 + 73), before removing VisPhysQuant's unmarked manufacturer figures.
- **Pushing trajectories (Part A, tracker item A12).** Neither MIT Push nor Omnipush can be downloaded today. Omnipush's authors say they lost the data. MIT Push might be restorable by its authors. Until then A12 is blocked.

## What was downloaded for this task

Everything is in the worktree's git-ignored `data/` folder; nothing downloaded is committed.

| What | Size on disk |
|---|---|
| XDen-1K: `metadata.json`, 882 x `dense_pc.ply`, & for object 0 only the mesh, X-rays, raw grid & photo | 606 MB |
| SMDRA: full repository (git clone, including its `.git` folder) | 229 MB |
| YCB: the paper PDF & `objects.json` | 3.2 MB |
| NeRF2Physics: 2 CSVs, README, one `transforms.json` (range requests into the 668 MB zip) | 0.1 MB kept, about 3 MB transferred |
| Physics 101: `mass`, `vol`, readme, objects page, one photo (range requests into the 4.8 GB zip) | under 0.1 MB kept, about 4.5 MB transferred |
| IDPP: the label JSON (range requests into two zips) | 7 KB kept, about 2 MB transferred |
| VisPhysQuant: `output.json` | 0.4 MB |

Zip listings (file names & sizes, no contents) were also read for the NeRF2Physics, Physics 101 & IDPP archives, a few megabytes in all. **Total: 838 MB on disk, against a 3 GB allowance.**

---

## 1. NeRF2Physics real-object set

- **Source.** Paper: Zhai et al., "Physical Property Understanding from Language-Embedded Feature Fields", CVPR 2024, arXiv 2404.04242. Code: https://github.com/ajzhai/NeRF2Physics.
- **Download.** https://uofi.box.com/shared/static/2z6wk2fpkqdg6jg5o8ebii7m94ax5ufa.zip, one zip, **668 MB**. (The 77 GB figure belongs to the paper's other download, the ABO-500 zip, which the server reports as 77.3 GB; it was not opened.) No form, no login. The server supports range requests, so the labels can be read with about 4 MB of transfer.
- **Label files.** `friction_measurements.csv` (272 bytes, 6 rows), `hardness_measurements.csv` (1.1 KB, 31 rows), `README.md`.
- **Licence.** The dataset README states none. The code repository is MIT ("MIT License, Copyright (c) 2024 ajzhai"). Whether MIT is meant to cover the data is **(unverified)**.
- **What is measured & how.** From the dataset README: "manually measured pointwise friction coefficient (dynamic friction on felt surface) and Shore hardness measurements". From the paper: kinetic friction "collected on 6 surfaces using an iOLab with fabric pads attached, averaging over 10 trials"; hardness at 31 points with Gain Express Shore A & D durometers, averaged over 3 trials, with Shore D used when Shore A read above 90.
- **Units.** Friction: dimensionless. Hardness: Shore A or Shore D scale units (0 to 100).
- **Counts.** 13 scenes. The paper says 15 household objects. Friction: 6 points on 6 surfaces (drawer, gray mat, cardboard, brick, carpet, table). Hardness: 31 points on 11 objects.
- **Inputs that come with it.** Multi-view photos (60 to 119 per scene; 994 x 738 in the one scene whose camera file was read) with camera poses in `transforms.json` (Polycam / Nerfstudio layout). Two scenes also have raw Polycam keyframes with depth & confidence maps. No meshes.
- **Label layout.** Each row is one point: object, image file name, pixel `(i, j)`, value. `i` is taken to be the column & `j` the row: the files do not say, but `i` reaches 903 & the images we checked are 994 wide by 738 high **(inferred)**.
- **Serves.** `friction`, weakly. Mismatches: (1) kinetic friction against a **felt pad**, not against a table top; (2) a point on a surface, not a whole object; (3) two of the six are background surfaces (carpet, table), not objects; (4) six numbers.
- **Blockers.** None for access.
- **Verdict.** Usable now, as a sanity check. Do not report an error statistic on six points as if it were a benchmark result.

## 2. IPE-Real

- **Source.** Chen et al., "IPE: Inverse Physics Engine for Video", arXiv 2612.06280 (v2). Project page https://inverse-physics-engine.github.io/. Code https://github.com/phai-lab/IPE (Apache-2.0).
- **Download.** **Not released.** The repository's `docs/EVALUATION.md` reads, in full: "The evaluation code and the test sets are coming soon." The paper says the authors "will release" IPE-Real. The Hugging Face repository `nnuochen/IPE` holds model weights only, & no dataset named IPE-Real exists under that account.
- **What the paper says is in it** (from the paper; no file could be inspected): 364 real clips. Sliding: 90 clips, a wooden block on one of 9 hidden bottom pads; friction is the tangent of the tilt angle at which the block starts to slide, read from a digital angle gauge, so it is **static** friction, range 0.128 to 0.420. Collision: 110 clips, a 180 mL tin holding one of 11 loads, weighed on a digital scale, density 135 to 4,096 kg/m^3. Squeeze: 164 clips of foam blocks with stiffness from a compression rig.
- **Licence.** Not stated for the dataset.
- **Would serve.** `friction` (static, pad against board; our parameter is sliding friction, & static is normally higher) & density.
- **Verdict.** Unusable today. Worth checking again: the repository was last pushed on 2026-12-04, so a release may be near.

## 3. SMDRA, Surface Material Dataset for Robotics Applications

- **Source.** Noh, Nam, Ahn, Chae, Lee, Gillespie & Hong, ICPR 2020 (IEEE, DOI 10.1109/ICPR48806.2021.9412784). Repository: https://github.com/donghunnoh/Surface-Material-Dataset-for-Robotics-Applications.
- **Download.** `git clone --depth 1` of that repository. 115 MB as reported by GitHub; 229 MB on disk including `.git`.
- **Label file.** `SMDRA/RGBDF.json`, 2.4 MB, COCO format.
- **Licence.** MIT (the repository's `LICENSE` file).
- **What the files contain.** 388 images of 194 layouts: one 16-bit depth image & one 8-bit infrared image per layout, 557 x 557. **There are no colour images**, despite "RGB-D" in the title; the authors' example notebook loads the infrared image where colour would go. 1,476 hand-drawn outlines in 9 categories with short codes. The example notebook gives the names: carpet, grass, wood, plastic, concrete, sand, rubber, stainless steel, cardboard, plus tile as the un-outlined floor.
- **What is measured.** Each outline carries `friction_coeff` for the materials in its layout. Eight materials have values. **Plastic & tile have none**: the notebook fills them in with a random draw, so those two are not answer keys. Values differ a little between layouts (68 distinct values per material), so friction was measured per layout. Mean friction: rubber 0.467, cardboard 0.263, wood 0.233, stainless steel 0.178, carpet 0.166, grass 0.148, concrete 0.116, sand 0.057, with a spread of 0.002 to 0.008 across layouts.
- **How it was measured: (unverified).** The abstract says only "A newly developed friction measuring device was used". The paper is paywalled & has no open copy, so we could not read: what the device's probe is made of, whether the value is static or kinetic, & the load. Each outline also has a `current` field, & friction is 0.28 to 0.36 times it, which suggests friction is computed from a motor current. The values are low for these materials, which fits a hard, smooth probe.
- **Units.** Dimensionless.
- **Serves.** `friction` by material: a check on B6's material table. Mismatch: it is each material against the authors' probe, not against a table or another everyday surface. Safe use: compare the **ranking** of materials. Unsafe use: compare absolute values.
- **Blockers.** The paywalled paper. Someone with IEEE access could settle the unverified points in ten minutes.
- **Verdict.** Usable now, with that restriction.

## 4. XDen-1K

- **Source.** Zhang et al., "XDen-1K: A Density Field Dataset of Real-World Objects", arXiv 2512.10668 (ECCV 2026 per the dataset card). Project page https://xden-1k.github.io.
- **Download.** https://huggingface.co/datasets/zhangjxx/XDen-1K, public, no form. **882 objects** are there (ids 0 to 881), not 1,000. Total **16.1 GB**, of which the meshes are 14.5 GB.
- **Files per object.** `dense_pc.ply` (density points, 0.7 MB on average, 0.61 GB in all), `optimized_lac.nii.gz` (the raw 256^3 grid, 0.27 GB in all), `lat.nii.gz` & `pa.nii.gz` (the two X-rays, 0.46 GB in all), `ori_image.jpg` (one photo, 0.19 GB in all; object 516 has none), `mesh.glb` (textured 3D model split into parts, 4 to 29 MB each), `part_lac_density.json` (per-part values, under 1 KB). Plus one `metadata.json` (114 KB) with category & size for every object; 154 categories.
- **Licence.** "cc-by-4.0" on the dataset card.
- **What is measured.** The two X-ray images, & the object's size in `metadata.json` (centimetres). The dataset card's README calls the size field "scale"; in the file it is named "size".
- **What is derived.** Everything we want. From the paper: biplanar X-rays (TaoImage Eagle Eye, 100 kV); each part of the mesh is assumed to be one uniform material with one attenuation coefficient; the coefficients are optimised until simulated X-rays match the real ones; density = attenuation / 0.17, a single constant although the paper's own table of materials spans 0.15 to 0.19. Center of mass is then computed from that field.
- **How good is it.** The paper reports **no comparison of total mass against a scale** & no center-of-mass check against a physical measurement. Its only outside check is against CT scans for 5 objects, which it calls "not perfect ground truth". We saw steel pliers with reconstructed densities of 4.6 to 12.4 g/cm^3 (steel is 7.8), so absolute density can be off by tens of percent.
- **Units.** Density in g/cm^3 (the `intensity` column of `dense_pc.ply`). Positions normalised so the longest side spans -1 to 1 around the bounding-box center; multiply by half the longest side from `metadata.json` to get centimetres. The mesh uses the same frame (its vertices are in millimetres with a node scale of 2 / longest side). The grid cell works out to about 1.57 mm for every object we checked.
- **Inputs.** One photo, a textured mesh with parts, two X-rays. No multi-view images, no depth, no video.
- **Serves.** `com_x` / `com_y` (& `mass`, roughly). Mismatches: (1) derived, not measured; (2) the offset is 3D in the mesh's axes, & the dataset does not say which way is up when the object rests on a table, so choosing the two in-plane components needs a resting pose; (3) the "geometric center" is ambiguous for real shapes, so the loader reports the offset both from the bounding-box center & from the shape's own centroid.
- **Blockers.** None for access. The meshes (needed to render images or find resting poses) are 14.5 GB, over this task's allowance.
- **Verdict.** Usable now, & the only option for center of mass. Every result that uses it must say "X-ray-derived".

**What the loader found across all 882 objects** (our own analysis of the downloaded point clouds, 2026-12-19):

- **Scale check.** For 855 objects the grid cell comes out between 1.40 & 1.70 mm (median 1.56 mm), as expected if every object was scanned on the same machine. That agreement is what confirms the "longest side maps to -1..1" reading of the files. For the rest, the grid & the listed size describe different boxes (for example bottle 105: listed 5.7 x 19.9 x 5.7 cm, grid 20.5 x 2.2 x 20.5 cm).
- **54 objects are left out by default**: any object where an axis of the grid differs from the listed size by more than 25% & by more than two grid cells. 828 remain, in 148 categories. Pass `include_inconsistent=True` to see the others with the reason attached.
- **Absolute density is unreliable for metal.** Among the 828, 142 have a part denser than 8 g/cm^3 (steel is 7.8), 20 have a part above 12, & 3 have a part above 22.6, denser than osmium, the densest element. The worst is a clip at 64 g/cm^3. So `mass` from this dataset is a rough figure. Center of mass depends only on the ratios between parts & is less exposed, but a part with a wildly wrong density does pull it.
- **Derived mass.** 4 g to 2.5 kg, median 110 g.
- **How far the center of mass sits from the center.** Offset from the bounding-box center, on the worst axis: median 0.58 cm (6.9% of that side), 95th percentile 3.5 cm (21%). Most of that is shape (a hammer's head). The part caused by uneven density, measured as offset from the shape's own centroid: median 0.18 cm (2.0% of the side), 95th percentile 2.2 cm (13%). It exceeds 5% of a side for 25% of objects & 10% for 10%.
- **69 objects have a single density** throughout, so their center of mass is simply the centroid of the shape & says nothing about hidden weight.
- Loading & analysing all 882 point clouds takes about 30 seconds.

## 5. MIT Push

- **Source.** Yu, Bauza, Fazeli & Rodriguez, "More than a Million Ways to Be Pushed", IROS 2016, arXiv 1604.04038. Page: https://web.mit.edu/mcube/push-dataset/ (the same page is at https://mcube.mit.edu/push-dataset/).
- **Download.** **Broken.** All nine data links on the page are Dropbox links (four surface folders, repeated pushes, friction maps, a validation zip, a list of unreliable files, the mesh zip). On 2026-12-19 every one returned Dropbox's error page instead of a file, including with `dl=1`, which on a live link redirects straight to the file. No mirror turned up in a Hugging Face dataset search or a web search, & the Wayback Machine's availability lookup returned no snapshot for the links tried (it answered with an error for the Dropbox addresses). Why the links are dead (deleted, disabled, or traffic-limited) is **(unverified)**: the error page builds its message in JavaScript, which we could not render.
- **Licence.** None stated on the page.
- **What the paper says was measured.** 11 stainless-steel shapes, masses in the paper's Table III: rect1 837 g, rect2 1045 g, rect3 1251 g, hex 983 g, ellip1 894 g, ellip2 1110 g, ellip3 1334 g, butter 1197 g, tri1 803 g, tri2 983 g, tri3 1133 g, with moments of inertia. Four surfaces: ABS, Delrin, plywood, polyurethane. Object pose from Vicon (stated accuracy 0.5 mm & 0.5 degrees), pusher pose from the robot, pusher force from an ATI Gamma force-torque sensor, all logged at 250 Hz. Pusher-object friction about 0.25 from a variable-slope test. Object-surface kinetic friction from dragging a caged rect1 at 20 mm/s: roughly ABS 0.13 to 0.15, Delrin 0.12 to 0.16, plywood 0.24 to 0.28, polyurethane 0.28 to 0.29 (before & after wear), with polyurethane rising toward 1.0 at high speed.
- **Trajectory format** (from the dataset page & the processing code at https://github.com/mcubelab/pdproc; no data file could be opened, so this is **(unverified against real files)**):
  - One push per file, as both `.json` & `.h5`, grouped as `<surface>/<object>/<object>_h5.zip`.
  - File name encodes the push: `..._a=<acceleration, mm/s^2>_v=<speed, mm/s>_i=<side number>_s=<contact point along the side, 0 to 1>_t=<push angle from the side's normal, rad>.h5`.
  - Three arrays, **not time-synchronised with each other**:
    - `tip_pose`: rows of `[time s, x m, y m, angle rad]`, pusher tip in the robot frame.
    - `object_pose`: rows of `[time s, x m, y m, angle rad]`, object center in the robot frame.
    - `ft_wrench`: rows of `[time s, force x N, force y N, torque z N m]`.
  - Pushes are 5 cm straight lines. The grid is 10 speeds (10 to 500 mm/s), 9 accelerations, 9 angles (0, +-20, +-40, +-60, +-80 degrees) & 33 to 44 contact points per object: about 6,000 pushes per object per surface.
  - The authors' preprocessing script removes repeated rows, unwraps jumps in the angle, resamples all three streams to one rate (default 180 Hz), & shifts each push so the object starts at the origin with zero angle. It writes `object` (n x 3: x, y, angle), `tip` (n x 2) & `force` (n x 3) plus the push settings.
- **Would serve.** Part A, very well: known mass, measured friction per surface, clean planar pushes. Center of mass is the centroid of a uniform steel shape.
- **Verdict.** Unusable today. To unblock: email the authors (the page links to their home pages) & ask them to restore the links. That is a request on the owner's behalf, so it was not done here.

## 6. Omnipush

- **Source.** Bauza et al., "Omnipush: accurate, diverse, real-world dataset of pushing dynamics with RGB-D video", IROS 2019, arXiv 1910.00618. Page: https://web.mit.edu/mcube/omnipush-dataset/.
- **Download.** **Gone, apparently for good.** The main data is on `ftp://omnipush.mit.edu/omnipush/`; the connection timed out (host 18.18.80.21, port 21). The page explains why, in a notice dated January 2023: "In 2021, the Omnipush dataset was hacked and, unfortunatelly, our backup storage system failed." It says the authors can still provide three things (object models without weights, individual object parts, & the video-prediction subset) & asks anyone who downloaded the rest before the hack to send it back. So the authors themselves no longer have the pose data. The three surviving pieces are Dropbox links, & they fail the same way as MIT Push's.
- **Licence.** "This data is licensed by the authors under a Creative Commons Attribution 4.0 International License."
- **What the paper says is in it.** 250 objects, 250 pushes each. Each object is a 100.5 g central piece with four magnetic sides chosen from: concave 74.1 g, triangular 94.1 g, circular 67.5 g, rectangular 31.2 g. Sides can carry an extra weight: small 60 g or large 150 g, placed 35 mm from the center (50 mm for the triangle's outer position). So total mass & center of mass are **computable from the object's name** (for example `1a3a4a2B`: side types 1 to 4, letters a/b/c for no/small/large weight, capitals for the outer position), but the paper does not say they were measured as a whole, & no label file is described. That makes mass & center of mass here derived from measured piece weights.
- **Trajectory format** (from the paper & page; **(unverified against real files)**): 5 cm straight pushes lasting 1 s on ABS (friction "around 0.15"), plus a plywood subset. Object pose `(x, y, angle)` from Vicon & pusher position `(x, y)` from the robot at 250 Hz; RGB-D video from a RealSense D415 at 640 x 480, 30 Hz. Formats: ROS bag (everything, with video), HDF5 & JSON (poses only), `json_simple` (start & end poses only), & `.npy` arrays for the meta-learning baseline. No force data is mentioned.
- **Would serve.** Part A's center-of-mass calibration better than anything else that exists: the same shape with the weight moved around.
- **Verdict.** Unusable, & asking the authors is unlikely to help, since they are asking the public for copies. The only route is someone who downloaded it before August 2021. The video-prediction subset may still be obtainable from the authors; what it contains was not checked.

## 7. VisPhysQuant

- **Source.** Yokomizo et al., "PhysQuantAgent: An Inference Pipeline of Mass Estimation for Vision-Language Models", arXiv 2603.16958. Repository: https://github.com/hisasnow/PhysQuantAgent.
- **Download.** Released. The README links a public Google Drive folder, https://drive.google.com/drive/folders/1_molSezAg9AwjlT4ZHmOuUwGbuB-wVYt, holding `output.json` (0.4 MB) & `r3d_data.zip` (**13 GB** per Drive's own size note). No form or login for the label file.
- **Licence.** None stated: the repository has no licence file, & neither the paper nor the Drive folder gives terms. Evaluate on it; do not redistribute any of it.
- **What is measured & how.** From the paper: a "calibrated digital scale, TANITA KJ-212 (precision: +-0.3 g)". Objects too large or unsafe to weigh use manufacturer specifications instead. The label file does not mark which, so an unknown number of the 221 masses are not measurements.
- **Units.** `weight_kg`, kilograms.
- **Counts.** 221 objects in the file (the paper says about 300 in 87 categories; the README says recordings with personal information were excluded). Mass 0.001 to 5.08 kg, median 0.08 kg; 22 objects are under 10 g, where +-0.3 g matters.
- **Inputs.** RGB-D video from a LiDAR iPhone (Record3D), about 27 listed frames per object. The frames are inside the 13 GB zip as raw `.r3d` recordings & must be unpacked with the authors' script. No category, material or dimension labels in the file.
- **Serves.** `mass`. No mismatch in meaning. Depth gives real size, which our estimator needs.
- **Blockers.** 13 GB for the images, over this task's allowance. No licence.
- **Verdict.** Labels usable now; the full benchmark needs the owner's yes for a 13 GB download.

## 8. YCB object set

- **Source.** Calli et al., "Benchmarking in Manipulation Research: The Yale-CMU-Berkeley Object and Model Set", IEEE Robotics & Automation Magazine, Sept 2015. PDF: https://www.eng.yale.edu/grablab/pubs/Calli_RAM2015.pdf (3.2 MB). Scans: http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/.
- **Label "file".** There is none. Mass & dimensions are in **Table 2 of the paper**. `physest/datasets/ycb.py` extracts the table from the PDF text into a CSV.
- **Licence.** The website states "License for the data set: Creative Commons Attribution 4.0 International (CC BY 4.0)". The table is in the paper, which is the publisher's; we store only the numbers, locally.
- **What is measured & how.** Mass in grams & 1 to 3 dimensions in millimetres for 77 numbered objects. The paper says the set is provided "together with their physical properties (i.e., major dimensions and mass)" & says nothing more: the instrument, & whether food packages were weighed full, are **(unverified)**.
- **Counts.** 77 rows. 73 have a single mass, & 61 of those match a scan folder on the website. Three are sets with one mass per piece (nails, washers, cups) & one is "N/A" (marbles). Mass from 1 g (plastic nut) to 1,435 g.
- **Oddities in the table.** The wine glass is printed "Winelass". Peach & plum masses are printed "33g" & "25g". The nine-hole peg test is listed as 1,150 x 1,200 x 1,200 mm, which cannot be right for a tabletop toy (probably ten times too big). "Colored wood blocks 10.8 g" is one block. Dimension order is not defined.
- **Inputs.** For the scanned objects: high-resolution photos, RGB-D images & meshes, as one `.tgz` per object & type on the S3 site. Sizes were not totalled.
- **Serves.** `mass`. Caveat: labs' copies of these products have changed over the years, so the table describes the 2015 set.
- **Verdict.** Usable with effort (one command, needs `pypdf` for that command only).

## 9. Others found while looking

### IDPP real friction split (new, & the best friction answer key)

- **Source.** Zhan, Ma, Xie & Zisserman, "Inferring Dynamic Physical Properties from Video Foundation Models", arXiv 2510.02311 (CVPR 2026 workshop per the project page). Page https://www.robots.ox.ac.uk/~vgg/research/idpp/. Code https://github.com/xianzhengma/idpp (MIT).
- **Download.** https://huggingface.co/datasets/Oliver-Ma/IDPP-Data, public. The whole repository is 143 GB, almost all synthetic. The real friction clips with absolute labels are two zips under `video_zips/friction_absolute/`: `7.18_friction_test3_rgb_seg_videos_152frames_abs_test.zip` (196 MB, 36 clips: 16 disk, 16 LEGO, 4 pencil box) & `..._abs_train.zip` (114 MB, 16 clips of the paper box).
- **Label file.** `bounce_analysis_results.json` inside each zip (7 KB, identical in both): clip id to `{"gt_restitution": value}`. **The key is misnamed**; the values are friction coefficients. Evidence: the range 0.105 to 0.544 & its end points (pencil box on plastic paperboard, LEGO on gray towel) are exactly what the paper reports for friction.
- **Licence.** The dataset card says `apache-2.0`. The paper says "All datasets will be made publicly available upon paper acceptance under the CC-BY-4.0 license". Either permits our use with credit.
- **What is measured & how.** From the paper: for each object-surface pair the authors "use a spring dynamometer to measure the friction force" while dragging the object at constant speed, record its weight G, & take friction = F / G. That is **kinetic** friction of the whole object on the surface. Number of repeats & object masses are not given.
- **Counts.** 5 objects (disk, LEGO, pencil box, paper box, wooden box) on 6 surfaces (table, tablecloth, kitchen paper, plastic paperboard, gray towel, red towel): 28 pairs with labels (the wooden box has 4 surfaces). 105 labelled clip ids. The two absolute-value zips contain 52 of those clips. The other 53 labelled ids (all 13 wooden-box clips among them) are not in those two zips. The two `friction_relative` zips (1.7 GB & 1.0 GB) hold the same kind of clips, named `video_<n>_id_<0 or 1>_friction_test_test_test_<coefficient>_<clip id>_<rgb or red2>.mp4`; they add 17 more clips (6 of the wooden box). In all, **69 of the 105 labelled clips & 23 of the 28 pairs have a released video**; 36 labelled ids have none. The coefficient written into each of those file names equals the value under `gt_restitution` for the same clip, in every case, which confirms that the misnamed key holds friction.
- **Inputs.** Video, shot on an iPhone per the paper. Clip ids carry `c1` or `c2`, presumably two camera positions **(unverified)**. Each clip comes plain (`_rgb.mp4`) & with the object circled (`_red2.mp4`). The object comes down a small ramp & slides to a stop on the surface. No depth, no object mass, no dimensions.
- **Serves.** `friction`, directly. It is also a possible Part A test: a sliding object decelerating under friction, with the answer known. Mismatch: surfaces are towels & paper rather than table tops, & one coefficient per pair is applied to all its clips.
- **Verdict.** Usable now.

### Physics 101 (new)

- **Source.** Wu, Lim, Zhang, Tenenbaum & Freeman, BMVC 2016. Page http://phys101.csail.mit.edu/.
- **Download.** http://phys101.csail.mit.edu/data/phys101_v1.0.zip, **4.8 GB** (a `.tar` of the same is also offered). No form. Range requests work, so the labels cost about 5 MB of transfer.
- **Label files.** `objects/mass` (1.6 KB) & `objects/vol` (1.6 KB): one "`<id> <number>`" line per object, in different orders in the two files.
- **Licence.** None stated in `readme.txt` or on the page.
- **What is measured & how.** From the readme: "file 'mass' lists the mass of objects (in grams), and 'vol' lists the volume of objects (in milliliters)". From the paper: "We record the mass and volume of each object". Instrument & method are not described. Masses are listed to 0.1 g; the lightest foam piece is 0.1 g.
- **Counts.** 101 objects in 15 material groups. 3,038 takes x 5 videos = 15,190 videos: ramp (sliding or not on a 10 or 20 degree slope), spring, fall, liquid, multi.
- **Inputs.** One small catalogue photo per object; per take, two DSLR videos & Kinect colour, depth & registered videos.
- **Serves.** `mass`, & density (mass / volume). **Not friction**: the ramp videos depend on friction but no coefficient was measured.
- **Verdict.** Usable now for mass & density.

### PhysAssets (from PhysGM, arXiv 2508.13911)

- **Exists?** Yes: https://huggingface.co/datasets/yaya234/PhysAssets, 72 GB in 7 parts, licence `odc-by`. The repository README calls it a subset of "20,000+" Objaverse objects; the paper's full set is about 50,000.
- **Measured?** **No.** The paper says the labels come from "a large Multimodal Large Language Model (MLLM) Qwen3VL" looking at 8 rendered views. Material class is chosen from a fixed list; Young's modulus & Poisson's ratio are looked up from text descriptions.
- **Which properties?** Material class, Young's modulus, Poisson's ratio. No mass, no friction, no center of mass.
- **Verdict.** Unusable as an answer key on both counts. It may not be used as a right answer anywhere.

### ABO-500

Already in the repo (B1). For completeness: its masses are the weights from Amazon listings. The NeRF2Physics paper describes ABO as containing "mass measurements" & does not say how they were made. They are seller-entered, so ABO-500 is the weakest of the mass answer keys; the three scale-measured sets above are better checks.

## Loaders

Every loader returns a list of `AnswerKey` records (`physest/datasets/answer_keys.py`): dataset, object id, values in SI units, a sentence per value saying how it was obtained (starting "measured" or "derived", so code can filter), extra facts as text, & relative paths to the images or videos.

| Module | Get the labels | Records |
|---|---|---|
| `idpp.py` | `uv run python -m physest.datasets.idpp --fetch` | 105 clips, 28 pairs: `friction` |
| `nerf2physics.py` | `uv run python -m physest.datasets.nerf2physics --fetch` | 6 x `friction`, 31 x `shore_a` or `shore_d` |
| `smdra.py` | `git clone --depth 1 <repo> data/smdra` | 544 x `friction` (8 materials) |
| `xden1k.py` | `uv run python -m physest.datasets.xden1k --download` | 828 x `com_x/y/z`, `mass`, sizes (882 with `include_inconsistent=True`) |
| `phys101.py` | `uv run python -m physest.datasets.phys101 --fetch` | 101 x `mass`, `volume_m3`, `density_kg_m3` |
| `visphysquant.py` | `uv run python -m physest.datasets.visphysquant --fetch` | 221 x `mass` |
| `ycb.py` | `uv run --with pypdf python -m physest.datasets.ycb --fetch` | 73 x `mass`, dimensions |

`remote.py` holds the shared download code, including reading single files out of a remote zip with HTTP range requests. That is what lets the labels of a 4.8 GB archive be fetched in a few megabytes.

## Open questions for the owner

1. **Dead pushing datasets.** Should someone email the MIT authors about MIT Push? (Omnipush's own authors say they lost it.) Without MIT Push, tracker item A12 has no real pushing data; the IDPP sliding clips are the nearest substitute, for friction only.
2. **13 GB for VisPhysQuant images**, & **14.5 GB for XDen-1K meshes**: both are needed before those sets can be used end to end, & both are over this task's 3 GB allowance.
3. **SMDRA's paper.** Anyone with IEEE Xplore access can resolve the unverified points (probe material, static or kinetic).
4. **Center of mass has no measured answer key at all.** If "derived from X-ray" is not good enough under the measured-only rule, the honest position is that center-of-mass accuracy cannot currently be scored against real objects, only in simulation.

## Friction sources found for B39 (2026-12-27)

Searched for measured friction of everyday objects & surfaces. "Read" means the values were copied to `data/b39/` (not in the repo). None needed a form or an account.

| source | pairs | how measured | static or kinetic | photos | licence | status |
|---|---|---|---|---|---|---|
| [Matheus & Dollar, IROS 2010](https://www.eng.yale.edu/grablab/pubs/matheus_iros2010.pdf), "Objects of Daily Living" | 215: 65 household objects on 3 surfaces, 7 of them on 6 | pushed by a probe with a force sensor, repeated, mean & std given | static | a few examples, not per object | IEEE copyright on the paper | **read**, development |
| [The Physics Factbook](https://hypertextbook.com/facts/2005/wood.shtml): wood, aluminum, rubber, granite, glass & paper pages | 23 | students' tilt test with an accelerometer, one trial | static | the set-up only | "educational, fair use website" | **read**, development |
| [PhyPush, arXiv 2605.26284](https://arxiv.org/abs/2605.26284) | 47 conditions; 4 objects, so at most 12 different pairs on 3 surfaces (rough wood, smooth wood, rubber) | timed slide down a slope, on video | kinetic | in the paper's figures | CC BY 4.0 | **held out**, values not looked at |
| [Timoshenko oscillator, arXiv 1710.04481](https://arxiv.org/abs/1710.04481) | 8 rigid materials & 2 foams on PVC tube | oscillation period | kinetic | the set-up only | not checked | seen, not used: PVC tube is no household surface |
| [PEER report 2005/05](https://peer.berkeley.edu/publications/2005-05), lab equipment on lab benches | not counted | friction tests & a shake table (from its abstract) | not checked | likely | public PDF, 33 MB; terms not checked | not opened; a second held-out candidate |
| [PEER report 2005/07](https://peer.berkeley.edu/sites/default/files/peer_507_d._konstantinidis_n.makris.pdf), lab equipment on floors | not counted | slow pulls | likely both | likely | public PDF; terms not checked | not opened; heavy equipment |
| [Office furniture on carpet & vinyl, Bulletin NZSEE 51(1)](https://bulletin.nzsee.org.nz/article/view/41) | not counted | pull & shake-table tests | both | likely | public PDF; terms not checked | not opened. Its abstract gives 0.36 to 0.45 static without wheels |
| [Friction from vision, GTF set](https://www.martimbrandao.com/friction-from-vision/) | 43 floor surfaces against a robot's foot | not checked | static | **yes, one each,** plus 12 people's guesses from the photo | asks to be cited; no licence named | not downloaded. The best test of "can a photo show friction?" |
| [Penn Haptic Texture Toolkit](https://repository.upenn.edu/meam_papers/299) | 100 materials against a hand-held tool | force recordings; friction must be worked out | kinetic | yes | free with attribution | not downloaded; a tool tip, not an object on a table |

**Needs the owner** (paid or behind a wall): VDI 2700 part 14 & the Fraunhofer / DEKRA load-securing tables behind it (cartons, pallets, plywood); the journal versions of the PEER work; SMDRA's paper, which would say what its probe is made of. **Still not released:** no download of IPE-Real turned up (its paper is arXiv 2612.06280).
