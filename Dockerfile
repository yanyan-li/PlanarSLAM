# PlanarSLAM (Li et al., "RGB-D SLAM with Structural Regularities", ICRA 2021) - replication image.
#
# Ubuntu 18.04 (the authors' tested platform): OpenCV 3.2 + opencv_contrib (line_descriptor),
# PCL 1.8, Eigen 3.3, Pangolin v0.5 built from source; DBoW2/g2o/PlanarSLAM built with make -j3.
# The Pangolin map viewer and the PCL mesh viewer are always on in the upstream example, so the demo
# runs them inside Xvfb (Mesa software rendering); no GPU is needed.
#
# Build:
#   docker build --progress=plain -t osrr/yanyan-li__planarslam:demo .
# Demo (downloads TUM RGB-D fr3/structure_texture_far, ~0.5 GB, into the mounted /data on first run,
# runs Planar_SLAM on it, evaluates ATE against the ground truth and prints "[demo] RESULT: PASS|FAIL"):
#   mkdir -p data out
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#     -v "$PWD/data:/data" -v "$PWD/out:/out" osrr/yanyan-li__planarslam:demo
# Options (environment): SEQUENCE (TUM fr3 sequence name, default structure_texture_far),
#   SETTINGS (default Examples/RGB-D/TUM3.yaml), MAX_FRAMES (0 = all), ATE_MAX (PASS threshold, m, default 0.10),
#   DATA_DIR (/data), OUTPUT_DIR (/out; a temporary directory if unset or not writable).
FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl pkg-config \
        libeigen3-dev libboost-all-dev libglew-dev libgl1-mesa-dev libegl1-mesa-dev \
        libopencv-dev libopencv-contrib-dev libpcl-dev libvtk6-dev \
        xvfb xauth libgl1-mesa-dri python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# Pangolin v0.5 (last release that builds cleanly on 18.04 with C++11)
RUN git clone --depth 1 -b v0.5 https://github.com/stevenlovegrove/Pangolin.git /opt/Pangolin \
    && mkdir /opt/Pangolin/build && cd /opt/Pangolin/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PANGOLIN_PYTHON=OFF \
    && make -j3 install && cd / \
    && rm -rf /opt/Pangolin && ldconfig

COPY . /PlanarSLAM
WORKDIR /PlanarSLAM
# Same steps as upstream build.sh, with -j3 and without -march=native (portable image).
RUN sed -i 's/-march=native//g' CMakeLists.txt Thirdparty/DBoW2/CMakeLists.txt Thirdparty/g2o/CMakeLists.txt \
    && for d in Thirdparty/DBoW2 Thirdparty/g2o; do \
         mkdir -p $d/build && (cd $d/build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j3) || exit 1; done \
    && tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary \
    && mkdir -p build && (cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j3) \
    && test -x Examples/RGB-D/Planar_SLAM \
    && chmod 755 docker/run_demo.sh

RUN useradd -m -u 1000 slam && mkdir -p /data /out && chown slam:slam /data /out
USER slam
CMD ["/PlanarSLAM/docker/run_demo.sh"]
