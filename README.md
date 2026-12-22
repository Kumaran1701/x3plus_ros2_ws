# Perception-based Motion Planning for the Yahboom X3Plus Arm

I am working toward autonomous manipulation with the Yahboom X3Plus mobile
manipulator. The project is split into three stages: navigate the base to a
task, plan a collision-aware arm approach, then identify and perform the
manipulation task. This repository focuses on the second stage.

I built a pipeline that uses RGB-D captures to represent the nearby scene as
collision geometry, plans an arm trajectory with Drake, and sends that
trajectory to the physical robot through ROS 2. The goal is to plan around
workspaces without relying on a CAD model of every object in the scene.

## Demonstrations

The animated previews below play directly in the README. Click any preview to
open the full MP4. Each video combines the Meshcat planning view with two
camera views of the real arm executing the planned motion.

### Reach over and to the side of the cabinet

[![Animated preview of the reach-side demonstration](results_img_videos/previews/reach_side.gif)](results_img_videos/videos/reach_side.mp4)

### Reach above the gap

[![Animated preview of the reach-top demonstration](results_img_videos/previews/reach_top.gif)](results_img_videos/videos/reach_top.mp4)

### Reach inside the gap

[![Animated preview of the reach-inside demonstration](results_img_videos/previews/reach_inside.gif)](results_img_videos/videos/reach_inside.mp4)

These are arm approach demonstrations: the arm reaches the planned position
in the scene. The project does not yet detect a hole or perform insertion.

## How it works

```mermaid
flowchart LR
    A[RGB-D scene captures] --> B[Point cloud in world frame]
    B --> C[RANSAC planes<br/>Rasterized plane patches<br/>DBSCAN outlier clusters]
    C --> D[Convex collision geometry]
    D --> E[Drake scene and collision checker]
    E --> F[RRT-Connect arm planning]
    F --> G[ROS 2 trajectory streaming]
    G --> H[X3Plus arm]
```

For the examples below, the RGB-D frames are fused into a point cloud. Large
planes are segmented, rasterized into patches, and converted to convex hulls;
DBSCAN is used to cluster non-planar outliers. Drake uses this geometry for
collision checking and plans an arm path to a pre-task target. The current
default is RRT-Connect; the planner also contains an IRIS/GCS alternative.

### Example scene processing

The images below show the processing stages for one scene. They are an
illustration of the pipeline, not a quantitative measure of reconstruction
accuracy.

<table>
  <tr>
    <td align="center"><img src="results_img_videos/pictures/RGB%20Image.png" alt="RGB scene" width="260"><br>RGB scene</td>
    <td align="center"><img src="results_img_videos/pictures/1_Pointcloud.png" alt="Point cloud" width="260"><br>Point cloud</td>
    <td align="center"><img src="results_img_videos/pictures/2_PlaneSegment.png" alt="Segmented planes" width="260"><br>Plane segmentation</td>
  </tr>
  <tr>
    <td align="center"><img src="results_img_videos/pictures/3_Outliers.png" alt="Outlier points" width="260"><br>Outlier points</td>
    <td align="center"><img src="results_img_videos/pictures/4_Raster.png" alt="Rasterized plane patches" width="260"><br>Rasterized patches</td>
    <td align="center"><img src="results_img_videos/pictures/5_FinalCollision.png" alt="Final collision geometry" width="260"><br>Final collision geometry</td>
  </tr>
</table>

## A few design choices

- **RGB-D instead of complete CAD scene models:** the local geometry can be
  built from captures of the workspace. The task target itself is currently
  hand-selected in the planner.
- **Rasterized plane patches plus DBSCAN outlier clusters:** rasterization
  helps separate disconnected shapes on a shared plane; DBSCAN provides
  clusters for non-planar returns.
- **Convex hulls for collision checking:** Drake can check these efficiently.
  Hulls can fill concavities, while occlusion or sparse depth can leave parts
  of real objects out of the model.
- **RRT-Connect as the current default:** it is the active single-query
  approach planner. IRIS/GCS is retained as an alternative for growing a
  corridor of safe regions and optimizing a trajectory through it.

## Project status

| Stage | Status |
| --- | --- |
| **Mobile motion and localization to the task** | Not implemented. Nav2 with the robot's lidar is a likely direction. The current base strafe is for collecting scene captures, not autonomous navigation. |
| **Collision-aware arm approach planning** | Implemented and demonstrated in simulation and on the real arm for the three scenes above. |
| **Manipulation task** | Next: perceive a target hole and work toward insertion, initially allowing for an enlarged hole tolerance. |

The current planner ends at a pre-task position. It does not yet select the
target hole from perception, make contact, or insert a tool.

## Getting started

This is a ROS 2 workspace for the X3Plus, with a Drake-based planning
environment. Hardware demonstrations require the robot and its ROS 2
bringup; planning also requires the local RGB-D capture data and Drake model
assets. See the package READMEs for package-specific requirements and run
instructions.

```bash
cd ~/x3plus_ros2_ws
colcon build
source install/setup.bash
```

## Package documentation

- [`x3plus_bringup`](x3plus_bringup/README.md) — ROS 2 interface to the robot, sensors, and state estimation.
- [`x3plus_description`](x3plus_description/README.md) — robot descriptions and geometry assets.
- [`x3plus_perception_utils`](x3plus_perception_utils/README.md) — RGB-D capture and camera calibration.
- [`x3plus_drake_planner`](x3plus_drake_planner/README.md) — point-cloud geometry, collision checking, and arm planning.
- [`x3plus_motion_planner`](x3plus_motion_planner/README.md) — trajectory validation and execution, and the capture strafe.
