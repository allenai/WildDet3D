# Meta Quest Demo

3D object detection in AR/VR on Meta Quest.

<p align="center">
  <img src="../../assets/demo_meta_quest.gif" width="600">
</p>

Video: [assets/demo_meta_quest.mp4](../../assets/demo_meta_quest.mp4)

## Status

The Meta Quest client app shown in the video is **not included in this
repository yet**. This folder only contains this README for now; we will add
the code here when it is released. Follow
[issue #34](https://github.com/allenai/WildDet3D/issues/34) for updates.

## Running the model behind it

The headset demo calls the same `WildDet3DPredictor` as the other demos, so
you can run the model side today on frames captured from a headset (RGB, plus
camera intrinsics and, optionally, metric depth):

- Python API (text / box / point prompts, optional depth input): see
  [Inference in the main README](../../README.md#inference).
- Interactive web demo: [demo/huggingface](../huggingface/README.md).
- Video and tracking: [demo/tracking](../tracking/README.md).
