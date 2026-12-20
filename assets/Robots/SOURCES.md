# Part 1 model sources

## Unitree G1

[Unitree Robotics, unitree_ros at 37e8cf5](https://github.com/unitreerobotics/unitree_ros/tree/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/g1_description)

The original g1_29dof.urdf is stored as g1/g1.urdf, with the 36 referenced STL meshes. The upstream BSD 3-Clause license is in g1/LICENSE.

## Mobile ALOHA

[AgileX Robotics, mobile_aloha_sim at f799ae0](https://github.com/agilexrobotics/mobile_aloha_sim/tree/f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a)

The source is aloha_new_description/urdf/aloha_tracer2.urdf. The four arms, Tracer 2 base and RealSense D435 use 35 distinct mesh files. ROS package paths were replaced with relative paths. Xacro 2.1.1 expanded the camera include with use_mesh enabled to produce the standalone aloha/aloha.urdf.

The original package.xml files identify the licenses for each component. The RealSense camera description is copyright 2017 Intel Corporation, distributed under Apache 2.0. See aloha/realsense2_description/LICENSE.
