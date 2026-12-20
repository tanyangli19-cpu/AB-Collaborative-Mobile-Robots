# Graduation Project — Coordination Timing and Task Efficiency in a Heterogeneous Two-Robot System

# 毕业设计 — 异构双机器人系统中的协作时序与任务效率

**MSc Creative Robotics · Creative Computing Institute · University of the Arts London (UAL)**  
**2026 Graduation Project / 2026 毕业设计**

## Overview / 项目简介

This project explores how low-cost robots with complementary, limited capabilities cooperate to complete a shared task, and how coordination timing influences task efficiency and coordination costs. Robot A pushes a red block into a shared handover zone (W). Robot B uses a servo-driven magnetic lifting mechanism to pick up the block and transport it to a destination (D). An overhead USB camera provides shared visual feedback to a central Python controller.

本项目探索低成本、有限能力的异构机器人如何通过功能互补完成共同任务，以及协作时序对任务效率和协调成本的影响。A 车将红色木块推入交接区 W，B 车通过舵机升降与电磁铁拾取木块，并搬运至目标位置 D。顶部 USB 摄像头为中央 Python 控制程序提供共享视觉反馈。

## Demonstration Videos / 项目演示视频

| Video / 视频 | Description / 说明 | Link / 链接 |
| --- | --- | --- |
| Computer Screen Recording / 计算机录屏视角 | System operation through the computer interface, including visual detection and robot control. / 通过录屏展示系统运行、视觉识别与机器人控制。 | [Watch on YouTube](https://youtu.be/yXP--KkM7is) |
| Third-Person Perspective / 第三人称实拍视角 | Physical operation and collaborative task execution. / 展示实体机器人运行及完整协作任务。 | [Watch on YouTube](https://youtu.be/NPkejTurMQk) |

## Development Process / 开发历程

| Stage / 阶段 | Development focus / 开发内容 |
| --- | --- |
| 1. Individual robots / 单车开发 | Develop and test A's autonomous pushing and retreat; develop B's magnetic pickup, lifting, transport and placement. / 分别开发并验证 A 车自主推送与撤离，以及 B 车磁吸拾取、升降、运输与放置。 |
| 2. Two-robot integration / 双车集成 | Establish shared camera localisation, chassis and magnet calibration, a common handover zone and task-completion checks; connect A and B into one workflow. / 统一共享视觉定位、车体与磁吸位置标定、交接区域及任务完成判断，将两台车连接为完整搬运流程。 |
| 3. Research experiments / 策略实验 | Compare sequential, anticipatory and full-preposition strategies (S1, S2, S2P) and record timing and physical outcomes. / 对比顺序协作、提前协作及完整预定位策略，记录执行时间与实际交付结果。 |
| 4. Exhibition system / 展陈系统 | Adapt the controllers for supervised demonstrations, adding a Tkinter control panel, independent operation, sequential and simultaneous cycles, home-pose calibration and return-home functions. / 面向人工监督下的展陈演示进行集成，新增 Tkinter 控制面板、独立单车运行、顺序与并行完整循环、初始位姿标定及自动归位。 |

The released system focuses on single-block collaborative transport. Earlier stacking experiments are outside the scope of this release.

最终发布版本以单块木块的协作搬运为主，早期双木块堆叠实验不包含在本版本中。

## Repository Structure / 仓库结构

| Directory / 文件夹 | Contents / 内容 |
| --- | --- |
| [`code/`](code/) | Python control software, task coordination, desktop interface, Arduino firmware, calibration and raw run logs. / Python 控制软件、协作策略、桌面界面、Arduino 固件、标定和原始运行日志。 |
| [`models/`](models/) | Mechanical designs, CAD models and available fabrication files. / 机械结构、CAD 模型与可提供的制造文件。 |
| [`research/`](research/) | Dissertation, research documentation and experiment analysis. / 毕业论文、研究文档与实验分析。 |
| [`media/`](media/) | Project photographs, exhibition documentation and visual records. / 项目照片、展陈资料与视觉记录。 |

### Software Structure / 软件目录

```text
Repository root / 仓库根目录
├── README.md
├── .gitignore
├── code/
│   ├── main.py                         # Research entry / 研究入口
│   ├── config.py                       # Camera and marker settings / 相机与标记配置
│   ├── requirements.txt
│   ├── vision/                         # Camera, ArUco and red-block detection / 视觉
│   ├── control/                        # HTTP clients, navigation, planning / 运动控制
│   ├── tasks/
│   │   ├── ab_sequential_v1.py         # Research S1 / 顺序策略
│   │   ├── ab_anticipatory_v2.py       # Research S2 and S2P / 提前协作策略
│   │   ├── ab_stage_runner*.py         # Task execution adapters / 任务适配
│   │   ├── ab_preposition_v2.py        # Research prepositioning / 研究预定位
│   │   ├── ab_exhibition_panel.py      # Exhibition GUI / 展陈控制面板
│   │   ├── ab_exhibition_parallel.py   # Exhibition overlap / 展陈并行协作
│   │   ├── ab_exhibition_preposition.py # Exhibition B preposition / 展陈预定位
│   │   ├── ab_sequential_home.py       # Sequential cycle helpers / 顺序循环
│   │   ├── ab_return_home.py           # Home poses and return / 标定与归位
│   │   ├── auto_push_circle_stage3129.py    # Robot A mission / A 车任务
│   │   ├── auto_push_circle_one_stage3127.py # A controller dependency / A 车依赖
│   │   └── push_task_circle.py         # Circular handover planning / 圆形交接规划
│   ├── test_b_full_auto_handoff_v4_4_drop_optimized.py # Robot B mission / B 车任务
│   ├── test_b_pickup_geometry.py       # B geometry helper / B 车几何辅助
│   ├── b_shared_w.py
│   ├── b_single_block_geometry.py
│   ├── calibrate_*.py                  # Calibration utilities / 标定工具
│   ├── firmware/                      # Arduino sketches / 固件
│   └── data/                          # Geometry, zones, home poses, logs / 数据
├── models/
├── research/
└── media/
```

This overview is selective. Keep the software directory and relative paths intact: some `test_` and older-version scripts are runtime dependencies. / 以上为核心目录，部分测试命名和旧版本号脚本仍是正式运行依赖，需保留原有目录及相对路径。

## System Architecture / 系统架构

Two independent entry points share robot controllers and visual feedback. This is a logical architecture, not a literal call graph. / 两个独立入口共享底层控制与视觉反馈；下图为逻辑架构。

```text
Research experiments                    Exhibition operation
main.py                                 tasks/ab_exhibition_panel.py
       |                                        |
       v                                        v
S1 / S2 / S2P                           Tkinter desktop interface
Research coordination                   Independent A/B | Sequential
and trial recording                     Simultaneous | Return Home
       |                                        |
       +-------------------+--------------------+
                           |
                 Task execution & safety gates
                  任务执行与状态检查
                           |
           +---------------+----------------+
           |                                |
     Robot A mission                  Robot B mission
     Push to W, retreat               Pick up at W, deliver to D
     推送、撤离                        磁吸拾取、搬运、放置
           |                                |
           +---------------+----------------+
                           |
                    Navigation & control <--------- Shared visual feedback
                    导航与运动控制                  Overhead camera
                           |                        OpenCV / ArUco / red blocks
                         Wi-Fi / HTTP               顶视相机与目标识别
                           |
            +--------------+---------------+
            v                              v
      Arduino — Robot A              Arduino — Robot B
      Motors + push board             Motors + servo + electromagnet
      电机与推板                       电机、舵机与电磁铁
```

**Physical workflow / 实体工作流程:** Source → A → W → B → D.  
**Exhibition cycle / 展陈循环:** successful delivery → return to calibrated home poses.

Both robot controllers use Arduino UNO R4 WiFi. The central computer handles vision, task scheduling and motion decisions; Arduino firmware executes wheel and actuator commands.

两台机器人均使用 Arduino UNO R4 WiFi。中央计算机负责视觉识别、任务调度与运动决策，Arduino 固件负责执行车轮和执行机构控制指令。

## Hardware, Camera and Calibration / 硬件、摄像头与标定

### Camera and Visual Configuration / 摄像头与视觉参数

| Parameter / 参数 | Original setup / 原始配置 |
| --- | --- |
| Camera / 摄像头 | UGREEN CM171 USB webcam (1080p class), autofocus-capable / 绿联 CM171 USB 摄像头（1080p 级别，具有自动对焦功能） |
| Camera index / 设备编号 | `1` (may differ on another computer / 其他电脑可能不同) |
| Capture resolution / 运行分辨率 | 1280 × 720 pixels |
| Capture frame rate / 运行帧率 | 30 FPS requested and approximately 30 FPS observed / 请求及实测约 30 FPS |
| Backend and format / 采集后端与格式 | Windows DirectShow preferred; MJPG requested / 优先 DirectShow，申请 MJPG |
| ArUco dictionary / 标记字典 | `DICT_4X4_50` |
| Marker size / 标记尺寸 | 45 mm black-square side, excluding white border / 黑色方块边长 45 mm，不含白边 |
| Robot marker IDs / 机器人标记 | A = ID 0; B = ID 2 (legacy configuration may label ID 2 as C / 部分历史配置将 ID 2 命名为 C) |

The autofocus camera and its driver occasionally changed focus during robot motion, causing temporary image blur and ArUco tracking loss. Programmatic focus requests were not reliably enforced on the original device. During development, the driver settings dialog was therefore used to adjust focus manually; a driver focus value around 40 was useful in the original setup, but is not a physical focal length in millimetres or a transferable calibration value.

原摄像头具备自动对焦功能，但其驱动在机器人移动过程中可能自行改变焦距，引起画面短暂模糊和 ArUco 识别丢失。项目开发时，通过程序请求固定焦距并不能稳定生效，因此采用系统驱动设置窗口手动调焦；原场地中驱动焦距值约 40 较合适，但该值并非毫米单位的物理焦距，也不适用于所有设备。

A fixed-focus camera, or a camera with reliable manual focus and a securely mounted lens, may make repeated manual focus adjustment unnecessary. A different camera or lens still requires checking the image geometry and recalibrating where necessary. Stable focus does not itself guarantee compatible calibration.

若使用固定焦距摄像头，或可可靠锁定手动焦距的摄像头，并保证安装稳定，通常可以省去每次启动前的手动调焦步骤。但更换相机或镜头后仍应检查视觉几何关系，必要时重新标定；画面清晰并不意味着原标定参数仍然有效。

Camera settings are defined in `config.py` and shared capture code in `vision/camera.py`. Some legacy controllers and calibration utilities also contain their own camera constants; if the camera index or resolution changes, review these settings consistently.

摄像头配置主要位于 `config.py`，通用采集程序位于 `vision/camera.py`。部分历史控制器和标定工具仍有独立相机常量；更换设备编号或分辨率时，应同步检查相关脚本。

### Recalibration / 重新标定

Recheck calibration if camera height, pose, lens, resolution, marker size or mounting position, robot geometry, magnet position, or workspace layout changes. Back up the original configuration before generating new values. The original W/D/P and home points are image-dependent; do not reuse them blindly in a different installation.

当相机高度、位姿、镜头、分辨率、标记尺寸或安装位置、机器人结构、磁吸机构位置或场地布局发生变化时，应重新检查标定。生成新参数前，请备份原配置。原 W/D/P 及归位点依赖原始图像坐标，新场地中不可直接照搬。

The following tools are run from `code/` with the Python environment active. Rotation and magnet calibration may move hardware; follow their on-screen instructions under supervision.

以下工具均在 `code/` 目录、已激活的 Python 环境中使用。旋转中心及磁吸机构标定可能涉及硬件运动，应在人工监督下按程序提示操作。

| Calibration / 标定内容 | Tool or method / 工具与方法 | Configuration / 配置文件（相对于 code/） |
| --- | --- | --- |
| A rotation centre / A 旋转中心 | `python calibrate_rotation_center.py` | `data/robot_geometry.json` |
| B rotation centre / B 旋转中心 | `python calibrate_rotation_center_ab.py --robot B` | `data/robot_b_geometry.json` |
| B magnet contact position / B 磁吸位置 | `python calibrate_b_magnet_135.py` (current pickup reference: 134° / 当前拾取参考角度 134°) | `data/robot_b_geometry.json` |
| Handover zone W / 交接区 W | `python test_zones_circle.py` — draw circle, S to save / 绘制圆形，按 S 保存 | `data/zones_circle.json` |
| Destination D / 放置点 D | Right-click the intended drop point in the independent B controller while idle and disarmed / 在 B 独立程序空闲且未启用自动任务时右键设定 | `data/robot_b_auto_v4_config.json` |
| Research waiting point P / 研究等待点 P | `python -m tasks.choose_b_wait_point_v2` | `data/b_preposition_v2.json` |
| Exhibition waiting point P / 展陈等待点 P | Review `b_wait_point_px` and clearance settings for the actual layout / 按现场布局核对等待点与安全距离配置 | `data/b_exhibition_preposition.json` |
| Home positions and headings / 初始位置与朝向 | Panel **CALIBRATE HOME**, position both robots and press F to save when ready / 在面板中进行 HOME 标定，按 F 保存 | `data/ab_home_poses.json` |

**Calibration order / 标定顺序:** establish the camera view and robot rotation centres first, then magnet geometry, W/D/P and home poses. Recalibrating B's rotation centre with the AB tool writes a replacement geometry file, so the magnet calibration must be performed afterwards. Re-save home poses after geometry changes. The AB tool's `--robot A` option writes `robot_a_geometry_check.json` for checking; it is not a substitute for the main A calibration.

应先固定摄像头视角并标定车体旋转中心，再标定磁吸几何位置、W/D/P 及归位位姿。使用 AB 工具重新标定 B 旋转中心会重写其几何配置，因此随后必须重新标定磁吸位置。几何参数变化后也应重新保存 Home 位姿。AB 工具的 `--robot A` 选项生成辅助检查文件 `robot_a_geometry_check.json`，不替代 A 车正式标定。

## Getting Started / 运行准备

The prototype was developed on Windows with Conda. Dependencies include NumPy, Requests, OpenCV with ArUco support and Tkinter. Python 3.11 is a suggested environment, not a verified package-version lock.

项目在 Windows 和 Conda 环境下开发，依赖 NumPy、Requests、支持 ArUco 的 OpenCV 及 Tkinter。Python 3.11 为建议环境，并非经过完整验证的版本锁定。

From the repository root / 从仓库根目录执行：

```powershell
cd code
# If robot_env does not exist / 仅在尚未创建环境时执行
conda create -n robot_env python=3.11 tk
conda activate robot_env
python -m pip install -r requirements.txt
```

Before powered operation / 实车启动前：

1. Upload the corresponding Arduino sketches in `firmware/robot_A/` and `firmware/robot_B/robot_B_180/`. Configure Wi-Fi credentials locally, not in public commits. / 烧录对应固件，私下配置 Wi-Fi 凭据。
2. Set the actual robot IP addresses in `control/robot_client.py` and `control/robot_b_client.py`. / 设置两车实际 IP。
3. Check camera, markers, geometry and workspace calibration using the preceding section. / 按上节检查相机、标记、几何及场地标定。
4. Clear motion paths, confirm physical power cutoff and ensure the controllers can stop. / 清理运动路径，确认物理断电及停车功能。

All subsequent commands are run from `code/`. Do not open multiple independent camera-owning programs simultaneously.

下文命令均在 `code/` 目录中执行；同一时刻只允许运行一个独立占用 USB 摄像头的程序。

### Optional Manual Focus Setup / 可选手动调焦

For the original autofocus camera on Windows, run the following before launching a robot program. Adjust focus in the driver dialog, disable autofocus if the driver allows it, and close the dialog. Skip this step if focus is reliably fixed.

原自动对焦摄像头可在启动机器人程序前运行以下命令，通过驱动设置窗口调整焦距，在驱动支持时关闭自动对焦，然后关闭设置窗口。若焦距已可靠锁定，可跳过此步骤。

```powershell
python -c "import cv2; cap=cv2.VideoCapture(1,cv2.CAP_DSHOW); cap.set(cv2.CAP_PROP_SETTINGS,1); cap.release()"
```

This is a driver-specific workaround, not a guarantee that autofocus is disabled. Confirm both robot markers remain sharp and detectable before enabling motion.

该命令属于针对摄像头驱动的处理方式，不能保证自动对焦已关闭；开启运动前应确认两车的标记均清晰并可稳定识别。

## Research Experiments / 实际策略实验

Research trials compare coordination timing under controlled conditions using `main.py`, independently of the exhibition GUI. / 研究实验通过独立的 `main.py` 在受控条件下对比协作时序。

| Strategy / 策略 | Coordination rule / 协作规则 |
| --- | --- |
| S1 — Sequential / 顺序协作 | A completes pushing and retreats before B approaches. / A 完成推送并撤离后，B 开始接近。 |
| S2 — Anticipatory / 提前协作 | B may move toward P during A's task; reaching P is optional. / A 工作期间 B 可提前向 P 点移动，不强制到达 P 点。 |
| S2P — Full preposition / 完整预定位 | B must finish prepositioning at P before pickup proceeds, subject to safety checks and the bounded waiting time. / B 必须完成 P 点预定位后才能拾取，并受安全检查及等待时间上限约束。 |

### Run Physical Trials / 运行实车实验

```powershell
# S1 — Sequential
python main.py --strategy S1 --trial-id demo_S1_001

# S2 — Anticipatory (live prepositioning)
python main.py --strategy S2 --trial-id demo_S2_001 --enable-preposition

# S2P — Full preposition
python main.py --strategy S2 --trial-id demo_S2P_001 --enable-preposition --finish-to-p
```

Use a unique ID per trial. S2P is enabled through additional S2 arguments; S2 without `--enable-preposition` does not enable live B prepositioning. The commands shown above can move physical robots and require supervised operation. Preserve the same experimental conditions and configuration when comparing strategies.

每次实验使用唯一编号。S2P 通过 S2 的附加参数启用；未添加 `--enable-preposition` 的 S2 不会启用 B 车实际提前移动。以上命令涉及实车运动，需人工监督；对比策略时应尽量保持实验条件及配置一致。

**Research metric / 研究指标:** the primary duration is the interval from `A_MISSION_START` to the first `B_PHASE(DROP_RELEASE)` event. This measures a controller-defined task interval, not an independently observed landing time. It excludes the subsequent return-home cycle.

主要耗时指标为 A 车任务启动至 B 车首次进入释放阶段的事件间隔。这是由控制器事件定义的任务时长，不等同于独立测量的木块落地时间，也不包含后续归位。

## Exhibition System / 展陈控制系统

The December 2026 exhibition implementation is a separate Tkinter desktop application for supervised, repeatable demonstrations. It reuses the robot controllers and adapts coordination for practical exhibition operation. It is not the original three-strategy experimental interface, and its performance data should not be treated as directly equivalent to the dissertation trials.

2026 年 12 月展陈版本为独立的 Tkinter 桌面应用，面向人工监督下的重复演示。它复用底层机器人控制器，并针对实际展示优化协作流程。它并非论文原有三策略实验界面，其运行数据不能直接等同于论文实验数据。

### Launch the Desktop Panel / 启动桌面控制面板

The interface is `code/tasks/ab_exhibition_panel.py`. Run from `code/` with `robot_env` active. / 面板文件位于上述路径，在已激活环境的代码目录中运行：

```powershell
python -m tasks.ab_exhibition_panel
```

| Control / 按钮 | Function / 功能 |
| --- | --- |
| START AB SEQUENTIAL | A pushes and retreats, handover is checked, B picks up and delivers; successful delivery starts automatic return home. / A 推送撤离、交接检查、B 拾取搬运，交付成功后自动归位。 |
| START AB SIMULTANEOUS | B may preposition during A's task; pickup follows handover checks, then successful delivery starts return home. / A 工作期间 B 可提前靠近等待点，交接确认后拾取，交付成功后归位。 |
| START A ONLY | A pushes to W and retreats, without B delivery or automatic return. / A 单独推送至 W 并撤离，不包含 B 搬运或自动归位。 |
| START B ONLY | B picks up from W and deposits in the box, without automatic return. / B 单独从 W 拾取并投放至盒子，不自动归位。 |
| CALIBRATE HOME | Save both initial positions and headings. / 保存两车初始位置和朝向。 |
| CAREFUL HOME / FAST HOME | Return to calibrated home poses using tighter or more relaxed tolerances. / 使用谨慎或快速模式归位，分别采用较严或较宽松的容差。 |
| STOP / EXIT | Request an operational stop or close the application. / 请求停止当前任务或退出程序。 |

The automatic home profile for full AB cycles can be selected in the panel. Simultaneous operation uses interleaved short motor pulses and shared camera observations; it is not unrestricted simultaneous driving. The exhibition parallel gate requests a stop of both robots on marker loss and allows bounded recovery of up to five seconds. Faults or unconfirmed stops require inspection rather than continued automatic operation.

完整 AB 循环的自动归位模式可通过面板选择。并行协作基于共享视觉交错执行短运动脉冲，并非无约束的同时运动。展陈并行模块检测到标记丢失时会请求两车停车，并进行最长五秒的限时恢复；发生异常或未确认停车时应先检查，而非继续自动运行。

### Independent Controllers / 独立调试入口

For individual controller development and calibration checks, these programs may also be launched separately instead of the panel:

开展单车调试与标定检查时，也可不使用面板，分别启动以下程序：

```powershell
# Robot A / A 车
python -m tasks.auto_push_circle_stage3129

# Robot B / B 车
python test_b_full_auto_handoff_v4_4_drop_optimized.py
```

## Records, Limitations and Safety / 记录、局限与安全

| Records / 记录 | Purpose / 用途 |
| --- | --- |
| `code/data/ab_trials/` | Research strategy trials and CSV summaries. / 研究策略实验及 CSV 汇总。 |
| `code/data/ab_exhibition_trials/` | Exhibition operation events and cycle statistics. / 展陈运行事件及循环统计。 |
| `code/data/ab_home_trials/` | Standalone return-home experiments. / 独立归位实验。 |
| `research/` | Dissertation and interpretation of the research results. / 论文及研究结果分析。 |

Controller-reported task completion must be distinguished from independently confirmed physical success. Exhibition delivery completion and full-cycle completion (including return home) are also separate outcomes; a home failure does not necessarily mean delivery failed. Preserve meaningful unsuccessful trials as well as successful ones.

控制器记录的任务完成状态应与人工确认的实际交付结果区分。展陈的交付完成与完整循环完成（包含归位）是不同指标，归位失败并不必然意味着搬运失败。应保留有研究价值的成功与失败实验。

This is a supervised research prototype, not a certified autonomous or collision-free system. Lighting, focus, image calibration, battery condition, wheel slip, network reliability and uncertainty in magnetic pickup affect performance. Software STOP is not a substitute for physical motor power cutoff. Never continue movement after an unconfirmed stop; inspect the hardware and cut motor power if necessary. Support or remove any suspended load before confirming an empty magnet.

本项目为人工监督下的研究原型，并非通过安全认证的通用自主或无碰撞系统。光照、焦距、图像标定、电池状态、车轮打滑、网络稳定性及磁吸状态不确定性均会影响运行。软件 STOP 不替代物理电机断电；停车未确认时不得继续运动，应检查硬件并在必要时断开电机电源。确认磁铁为空前，应先支撑或取下悬挂物体。

The research records reflect the controller versions and conditions used at the time of those trials. Subsequent exhibition optimisations should not be assumed to reproduce the original research baseline. The cleaned release has not been independently revalidated on hardware. Private credentials and temporary caches should not be published.

研究记录对应当时的控制器版本与实验条件，后续展陈优化不应被视为原论文实验基线的完全复现。整理后的发布版本尚未独立进行实车复验；请勿上传私人网络凭据及临时开发缓存。

## Author / 作者

**Tanyang Li** — MSc Creative Robotics, University of the Arts London, 2026.

Research, physical prototyping, robot control, coordination experiments and exhibition system development.

研究、实体原型、机器人控制、协作实验及展陈系统开发。
