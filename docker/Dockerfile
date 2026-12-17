# Environment-only wrapper around the existing SuperMimic image.
# No project code is copied here: wheels/resources/tasks are bind-mounted at runtime.
# The base image already provides torch / mjlab 1.6.0 / MuJoCo-Warp / SuperMimic 0.1.0.
FROM supermimic:latest

ENV PYTHONPATH=/workspace/wheellegged_supermimic_rl \
    SUPERMIMIC_BANNER=0 \
    MUJOCO_GL=egl

WORKDIR /workspace/wheellegged_supermimic_rl

CMD ["bash"]
