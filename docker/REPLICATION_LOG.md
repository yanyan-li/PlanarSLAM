---
venue: ICRA
year: 2021
repo: yanyan-li__PlanarSLAM
url: https://github.com/yanyan-li/PlanarSLAM
commit: 08b5719
paper: RGB-D SLAM with Structural Regularities
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/associate.py, docker/evaluate_ate.py
base_image: ubuntu:18.04
gpu_required: "no"
data: downloaded TUM RGB-D fr3 structure_texture_far (0.5 GB) and structure_notexture_far
demo: Planar_SLAM on a TUM RGB-D fr3 sequence under Xvfb, then ATE RMSE vs ground truth; prints [demo] RESULT PASS/FAIL
run_command: docker build --progress=plain -t osrr/yanyan-li__planarslam:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/data:/data -v $PWD/out:/out osrr/yanyan-li__planarslam:demo
result: success
result_detail: "fr3 s-t-far (README example): 907/907 frames tracked, 162 KFs, ATE RMSE 0.037 m, planar mesh 3986 vertices; fr3 snot-far (paper Table I): ATE RMSE 0.026 m vs 0.022 m reported; ~70 ms/frame on 3 CPUs"
fixes: Pangolin v0.5 built from source; opencv_contrib line_descriptor from Ubuntu libopencv-contrib-dev; .dockerignore drops tracked prebuilt build/lib/binary; -march=native stripped in image copy; cmake 3.10 so no -S/-B; Xvfb for always-on Pangolin and PCL viewers; create ./mesh for mesh-viewer screenshots; own associate.py and ATE evaluator
image_size: 2.2 GB
build_minutes: 7
work_minutes: 40
date: "2026-12-18"
---

## Summary

PlanarSLAM (ManhattanSLAM; ORB-SLAM2 extended with lines, planes, Manhattan-frame rotation and planar meshing) builds
from source on Ubuntu 18.04 with distro OpenCV 3.2 + contrib, PCL 1.8 and Pangolin v0.5, and runs headless under
Xvfb on CPU only. On the README's example sequence (TUM fr3 structure_texture_far) it tracked all 907 frames with
ATE RMSE 0.037 m and wrote a planar mesh. On fr3 structure_notexture_far, the one TUM structure sequence from the
paper's Table I that I ran, ATE RMSE was 0.026 m (paper: 0.022 m). Single runs, no averaging.

## Repository

- C++ (ORB-SLAM2 fork): `src/`, `include/`, `g2oAddition/`, `Thirdparty/{DBoW2,g2o,triangle}`, `Examples/RGB-D/main.cc`
  (`Planar_SLAM` binary; viewer hard-wired on), settings `TUM1/2/3.yaml`, `ICL.yaml`, `TAMU.yaml`.
- Dependencies: OpenCV 3.x with contrib (`line_descriptor`), Eigen3, Pangolin, PCL (with VTK visualization).
- The repo tracks build artefacts (`Thirdparty/*/build`, `Thirdparty/*/lib`, prebuilt `Examples/RGB-D/Planar_SLAM`);
  these are excluded with `.dockerignore` so everything is built from source.
- No Dockerfile, no ROS, no neural networks. GPU not used.

## Steps

1. Read README/CMakeLists/build.sh/main.cc. `System` always starts the Pangolin viewer (main passes `true`), and
   `Tracking` always starts a PCL `PCLVisualizer` mesh viewer thread, so a display is required: I used `xvfb-run`.
2. Dockerfile on `ubuntu:18.04` (authors' tested OS): apt `libopencv-dev libopencv-contrib-dev libpcl-dev libvtk6-dev
   libeigen3-dev libboost-all-dev libglew-dev xvfb libgl1-mesa-dri python3-numpy`; Pangolin v0.5 from GitHub;
   then the `build.sh` steps with `make -j3`. cmake 3.10 has no `-S/-B`, so builds use `mkdir build && cd build`.
   `-march=native` is removed (with sed, in the image copy only) from all three CMakeLists for a portable image
   (consistently, to avoid Eigen alignment mismatches between g2o and the main library). Build succeeded at the
   first attempt (~7 min, 3 jobs, container builds limited by make -j3; runs use `--cpus=3`).
3. Demo script `docker/run_demo.sh`: download the sequence if missing, associate rgb/depth (`docker/associate.py`,
   same nearest-timestamp rule as TUM associate.py), run `Planar_SLAM` in Xvfb inside the output dir, evaluate ATE
   (`docker/evaluate_ate.py`, rigid SVD alignment as TUM `evaluate_ate.py`), PASS if >= 90% frames have poses and
   ATE RMSE <= 0.10 m.
4. First run (s-t-far): PASS, ATE 0.036 m in 68 s. The log contained ~2700 lines of
   `vtkPNGWriter ... Ran out of disk space`: `MeshViewer` saves `mesh/%06d.png` each update and the folder does not
   exist. The script now creates `./mesh`; the screenshots then save but are blank white offscreen (the PCL camera
   is never reset; README mentions having to press "R"), so they are not reported as a result.
5. Paper check: Table I does not include s-t-far; ran `SEQUENCE=structure_notexture_far` (snot-far).
6. Final rebuild and rerun of the default demo; non-root `USER slam` verified (demo runs as that user).

## Result

Default demo (fr3 structure_texture_far):

```
[demo] sequence rgbd_dataset_freiburg3_structure_texture_far: 907 associated RGB-D frames; output in /out
[demo] Planar_SLAM exit code 0 after 75 s (full log: /out/slam.log)
median tracking time: 0.0730661
mean tracking time: 0.0684954
[demo] map planes at last keyframe: 5
[demo] trajectory: 907 frame poses, 162 keyframes; mesh: element vertex 3986 element face 7407
{"poses_estimated": 907, "poses_matched": 904, "ate_rmse_m": 0.0372, "ate_mean_m": 0.0344, "ate_median_m": 0.0292, "ate_max_m": 0.0835}
[demo] ATE RMSE 0.0372 m over 904/907 frames (threshold 0.100 m)
[demo] RESULT: PASS
```

Paper sequence (SEQUENCE=structure_notexture_far):

```
[demo] sequence rgbd_dataset_freiburg3_structure_notexture_far: 794 associated RGB-D frames; output in /out
[demo] Planar_SLAM exit code 0 after 40 s (full log: /out/slam.log)
median tracking time: 0.0370424
[demo] trajectory: 794 frame poses, 20 keyframes
{"poses_estimated": 794, "poses_matched": 790, "ate_rmse_m": 0.0262, ...}
[demo] ATE RMSE 0.0262 m over 790/794 frames (threshold 0.100 m)
[demo] RESULT: PASS
```

| Sequence | Paper (Table I, Ours) | This run |
|---|---|---|
| fr3 snot-far | 0.022 m | 0.026 m |
| fr3 s-t-far (README example) | - | 0.037 m (first run 0.036 m) |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/yanyan-li__PlanarSLAM.git
cd yanyan-li__PlanarSLAM
docker build --progress=plain -t osrr/yanyan-li__planarslam:demo .
mkdir -p <data> <out>
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data -v <out>:/out osrr/yanyan-li__planarslam:demo
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e SEQUENCE=structure_notexture_far \
  -v <data>:/data -v <out>:/out osrr/yanyan-li__planarslam:demo
```

`<data>` and `<out>` must be writable by uid 1000 (the image's user `slam`); otherwise outputs go to a temp dir.

## Limitations / notes

- Only two TUM sequences, single runs (SLAM is multi-threaded and non-deterministic: s-t-far gave 0.036 and 0.037 m).
  ICL-NUIM and the other Table I sequences were not run; timing table not reproduced (3 CPUs, no -march=native).
- Viewers run against Xvfb/Mesa; mesh-viewer screenshots are blank offscreen; `MeshMap.ply` is the mesh output.
- The `New map created with N planes` message is printed at every keyframe (`CreateNewKeyFrame`), not on resets.
- Run CPU only (host GPU unavailable); the method does not use a GPU anyway.
- Later rerun of the same image (PR preparation, 2026-12-18, snot-far with 150 to 794 frames): Planar_SLAM crashed
  intermittently at start-up (`X Error of failed request: BadShmSeg`, `X_ShmDetach`, exit code 139) in 7 of 8
  runs, including the unmodified default command. Starting Xvfb with `-extension MIT-SHM` gave 7/7 passes, so
  `docker/run_demo.sh` now does that. Without `./mesh`, the log shows 149 times `vtkPNGWriter ... Ran out of disk
  space; deleting file(s) already written`.

## Reviewer note (2026-12-18)

Checked against the paper (arXiv 2010.07997 v2, Table I, "Translation RMSE (m)"):
- The proposed method ("Ours") reports 0.022 m on snot-far; the "Ours/-wo" variant (decoupled tracking without the refinement step) reports 0.026 m.
- There is no structure_texture_far row in any table, so the README example can't be compared.
- run_snotfar.log gives ATE RMSE 0.0262 m over 790/794 frames, and run_stfar.log 0.0372 m over 904/907 frames. Both end with `[demo] RESULT: PASS`.

The result stays success: the one Table I TUM sequence that was run is within 4 mm of the paper. Caveats: our 0.026 m happens to equal the paper's no-refinement figure rather than its full-method 0.022 m; there was a single run on 1 of 12 Table I sequences; ICL-NUIM and the timing table were not run; `-march=native` was removed in the image.
