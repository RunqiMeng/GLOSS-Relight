# Third-party components

- [Wan2.1](https://github.com/Wan-Video/Wan2.1) / [Wan-AI/Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B):
  original pretrained model; see the included upstream `BASE_MODEL_LICENSE.txt`.
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio):
  the Wan runtime modules were extracted and adapted from the implementation
  used in the original experiments. See its [Apache-2.0 license](https://github.com/modelscope/DiffSynth-Studio/blob/main/LICENSE);
  the Apache 2.0 license text is also included in BASE_MODEL_LICENSE.txt.
- [DSINE](https://github.com/baegwangbin/DSINE), using the authors' linked
  [Torch Hub implementation](https://github.com/hugoycj/DSINE-hub):
  code and checkpoints are installed separately.
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), Small:
  code and checkpoints are installed separately.
- [Torchvision RAFT](https://pytorch.org/vision/stable/models/raft.html):
  optional optical flow estimator; installed separately.

Third-party materials remain subject to their respective upstream terms.
The license for the newly authored GLOSS-Relight code and trained checkpoint
must be specified by the project owner before public distribution.
