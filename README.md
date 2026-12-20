# Graduation Project — Coordination Timing and Task Efficiency in a Heterogeneous Two-Robot System

# 毕业设计 — 异构双机器人系统中的协作时序与任务效率 

**MSc Creative Robotics · Creative Computing Institute · University of the Arts London (UAL)**  
**2026 Graduation Project / 2026 毕业设计**

## Overview / 项目简介

This project explores how low-cost robots with limited, complementary capabilities can cooperate to complete a shared physical task, and how different coordination strategies affect the balance between task efficiency and coordination costs.

本项目探索低成本、有限能力的异构机器人如何通过功能互补完成共同任务，以及不同协作策略如何影响任务效率与协调成本之间的平衡。

Two custom mobile robots work together on a tabletop. Robot A pushes a red block into a shared handover zone (W). Robot B picks it up using a servo-driven magnetic lifting mechanism and transports it to a designated destination (D). An overhead camera provides shared visual feedback for centralised task coordination.

两台自主设计的移动机器人在桌面场景中协作：A 车将红色木块推入交接区 W，B 车通过舵机升降与电磁铁拾取木块，并搬运至目标位置 D。顶部摄像头提供共享视觉反馈，由中央控制程序完成任务调度。

## Demonstration Videos / 项目演示视频

The following videos present the robotic collaboration system from
two complementary perspectives: the computer control interface
and an external physical view.

以下视频从计算机控制界面与第三人称实拍两个互补视角，
展示双机器人协作系统的实际运行过程。

| Video / 视频 | Description / 说明 | Link / 链接 |
| --- | --- | --- |
| Computer Screen Recording / 计算机录屏视角 | System operation through the computer interface, including visual detection and robot control. / 通过计算机界面展示系统运行、视觉识别与机器人控制过程。 | [Watch on YouTube](https://youtu.be/yXP--KkM7is) |
| Third-Person Perspective / 第三人称实拍视角 | Physical operation of the robotic system and collaborative task execution. / 展示实体机器人的实际运行与协作任务执行过程。 | [Watch on YouTube](https://youtu.be/NPkejTurMQk) |

## Project repository / 项目仓库

This repository brings together the physical robot designs, software, academic research and documentation of the final exhibition. It is intended both as a project portfolio and as a reference for reproducing the prototype.

本仓库汇集毕业设计的实体机器人设计、软件控制系统、学术研究及最终展陈记录，既用于展示完整项目成果，也为原型复现提供参考。

| Directory / 文件夹 | Contents and purpose / 内容与用途 |
| --- | --- |
| `code/` — Software & firmware / 代码 | Python robot control, shared vision, task planning, coordination strategies, the Tkinter exhibition panel, calibration, Arduino firmware and machine-readable experiment logs. / Python 机器人控制、共享视觉、任务规划、协作策略、Tkinter 展陈面板、标定工具、Arduino 固件及机器可读实验日志。 |
| `models/` — Mechanical design / 模型 | Robot A and B mechanical designs, chassis, pushing and magnetic lifting mechanisms, CAD models and fabrication files, where available. / A、B 两车机械结构、底盘、推板与磁吸升降机构，以及可提供的 CAD 模型和加工制造文件。 |
| `research/` — Dissertation & research / 论文与研究 | Dissertation, research methodology, experimental comparisons, results and supporting analysis. / 毕业论文、研究方法、协作策略对比、实验结果及相关分析。 |
| `media/` — Visual documentation / 媒体 | Prototype and exhibition photographs, control-panel screenshots, demonstration videos or video links. / 原型与展陈照片、控制面板截图、运行演示视频或视频链接。 |

The folders above separate the software implementation, physical design, research evidence and visual documentation. The software remains self-contained under `code/`; its calibration files and raw machine logs stay in `code/data/` so existing relative paths continue to work. Research summaries and dissertation materials belong under `research/`.

以上目录分别承担软件实现、实体设计、研究证据和视觉展示的功能。软件工程完整保留在 `code/` 内，标定数据和原始运行日志仍位于 `code/data/`，以保持原有相对路径有效；研究汇总与论文文稿则放在 `research/` 中。

## System design / 系统设计

| Component / 组件 | Function / 功能 |
| --- | --- |
| Robot A — Pusher / 推板车 | Ground-level pushing, target selection, approach planning and retreat / 平面推送、目标选择、接近规划与撤离 |
| Robot B — Magnetic carrier / 磁吸搬运车 | Magnetic pickup, lifting, transport and placement / 磁吸拾取、升降、搬运与放置 |
| Shared vision / 共享视觉 | ArUco localisation and red-block detection / 机器人定位与红色木块识别 |
| Central controller / 中央控制 | Python task scheduling, visual feedback, safety checks and logging / 任务调度、视觉反馈、安全检查与日志 |
| Embedded control / 嵌入式控制 | Arduino UNO R4 WiFi, motor and actuator control via Wi-Fi/HTTP / 无线通信、电机与执行机构控制 |

```text
Overhead USB camera
        ↓
Python + OpenCV (central controller)
        ├── Vision and geometry
        ├── Navigation and coordination
        ├── Safety checks and experiment logging
        ├── HTTP → Robot A → Drive motors + push board
        └── HTTP → Robot B → Drive motors + servo + electromagnet

Physical workflow: Source → A → W → B → D
Exhibition cycle:  Delivery → Return to calibrated home poses
```

The system uses `DICT_4X4_50` ArUco markers with a 45 mm black-square side length. The final AB implementation uses **ID 0 for A and ID 2 for B**. Some legacy configuration labels still refer to ID 2 as Robot C.

系统使用 `DICT_4X4_50` 字典，标记黑色方块边长 45 mm。最终 AB 系统中，A 车使用 ID 0，B 车使用 ID 2；部分早期配置仍保留 Robot C 的历史命名。

## Research and coordination / 研究与协作策略

| Strategy / 策略 | Coordination rule / 协作规则 |
| --- | --- |
| S1 — Sequential / 顺序协作 | A completes pushing and retreats before B approaches. / A 完成推送并撤离后，B 开始接近。 |
| S2 — Anticipatory / 提前协作 | B can move toward waiting point P during A's task; reaching P is optional. / A 工作期间 B 可提前向 P 点移动，不强制到达。 |
| S2P — Full preposition / 完整预定位 | B must finish prepositioning at P before pickup proceeds. / B 必须完成 P 点预定位后才能进入拾取阶段。 |

The experimental comparison focuses on execution time, coordination overhead and physical delivery outcomes. The primary timing metric is `A_MISSION_START` to the first `B_PHASE(DROP_RELEASE)` event, rather than the complete return-home cycle or independently measured landing time.

实验关注执行时间、协调开销与实际交付结果。主要时间指标为 A 车任务启动至 B 车首次进入释放阶段的事件间隔，不等同于完整归位循环或独立测量的木块落地时间。

## Exhibition version / 展陈版本

The December 2026 exhibition implementation adds a Tkinter desktop control panel for supervised demonstrations:

2026 年 12 月展陈版本新增 Tkinter 桌面控制面板，支持人工监督下的演示：

- **AB Sequential:** complete delivery followed by automatic return home / 顺序搬运及自动归位。
- **AB Simultaneous:** optional B prepositioning during A's work, followed by pickup, delivery and return home / B 提前移动、交接搬运及自动归位。
- **Independent A/B operation:** individual robot demonstrations / 单车独立演示。
- **Home calibration, Careful Home and Fast Home:** save initial poses and select return behaviour / 初始位姿标定及两种归位模式。
- **STOP and trial statistics:** supervised stopping and separate delivery/full-cycle counts / 停止控制及交付、完整循环统计。

The simultaneous mode interleaves short motor pulses using shared camera observations; it does not issue unrestricted simultaneous motor commands. Vision loss triggers a stop and bounded recovery (up to five seconds in the exhibition parallel gate). The final implementation focuses on single-block delivery. Earlier two-block stacking experiments are outside the scope of this release.

并行模式基于共享视觉交错执行短运动脉冲，并非无约束的双车同时运动。视觉丢失触发停车与限时恢复（展陈并行模块最多等待五秒）。最终版本以单块搬运为主，早期双块堆叠实验不包含在本发布版本中。

## Repository structure / 仓库结构

The intended repository layout is as follows. / 仓库按以下结构组织：

```text
Repository root / 仓库根目录
├── README.md                      # Project overview / 项目总览
├── .gitignore                     # Local files excluded from Git / 本地文件忽略规则
├── code/                          # Software and firmware / 软件与固件
│   ├── main.py                     # Research strategy entry point
│   ├── config.py                   # Camera and marker settings
│   ├── requirements.txt
│   ├── vision/                     # Camera, ArUco and block detection
│   ├── control/                    # HTTP clients, navigation, push planning
│   ├── tasks/                      # Task controllers and coordination
│   │   ├── ab_sequential_v1.py     # S1
│   │   ├── ab_anticipatory_v2.py    # S2 / S2P
│   │   ├── ab_exhibition_panel.py  # Desktop control panel
│   │   ├── ab_exhibition_parallel.py
│   │   ├── ab_exhibition_preposition.py
│   │   ├── ab_sequential_home.py
│   │   ├── ab_return_home.py       # Home calibration and return
│   │   ├── auto_push_circle_stage3129.py # A mission
│   │   └── push_task_circle.py     # Circular handover planning
│   ├── test_b_full_auto_handoff_v4_4_drop_optimized.py # B mission
│   ├── test_b_pickup_geometry.py   # B geometry helper
│   ├── calibrate_*.py              # Calibration utilities
│   ├── firmware/                  # Arduino sketches
│   └── data/                      # Geometry, zones, home poses and trial logs
├── models/                        # Mechanical models / 机械模型
├── research/                      # Dissertation and analysis / 论文与研究
└── media/                         # Photos, videos and visual records / 媒体记录
```

This is a selective directory overview, not an exhaustive listing. Files with `test_` prefixes or older version numbers may be runtime dependencies. In particular, retain the two B scripts above and `tasks/auto_push_circle_one_stage3127.py`.

以上为核心目录概览，并非全部文件。部分带 `test_` 前缀或旧版本号的脚本仍是运行依赖，包括上面列出的两个 B 车脚本以及 `tasks/auto_push_circle_one_stage3127.py`，不应直接删除。

## Getting started / 运行指南

The prototype was developed on Windows using Conda. Python dependencies include NumPy, Requests and OpenCV with ArUco support. The desktop panel also requires Tkinter. Package versions are not locked.

项目在 Windows 与 Conda 环境下开发，依赖 NumPy、Requests、带 ArUco 支持的 OpenCV，以及桌面面板所需的 Tkinter。依赖版本尚未锁定。

```powershell
conda create -n robot_env python=3.11 tk
conda activate robot_env
cd code
python -m pip install -r requirements.txt
```

Python 3.11 is a suggested setup, not a verified environment lock. Start in the repository root, enter the `code/` directory as shown above, and run all robot commands from that directory. Before powered operation:

Python 3.11 为建议环境，并非经过完整验证的锁定版本。请先从仓库根目录进入 `code/` 文件夹，后续机器人运行命令均在该目录下执行。实车启动前：

1. Upload the corresponding Arduino sketches in `firmware/robot_A/` and `firmware/robot_B/robot_B_180/`. Configure local Wi-Fi credentials privately. / 烧录对应固件，私下配置 Wi-Fi 凭据。
2. Update robot IP addresses in `control/robot_client.py` and `control/robot_b_client.py`. / 更新两车实际 IP。
3. Check camera index and resolution in `config.py` (snapshot: index 1, 1280 × 720, 30 FPS requested). / 检查摄像头编号、分辨率与帧率设置。
4. Verify geometry, W/D/P locations and home poses in `data/`; recalibrate for a changed physical setup. / 检查几何参数、区域坐标与归位位姿，场地变化后重新标定。
5. Clear movement paths and verify physical power cutoff. / 清理运动路径并确认可物理断电。

### Exhibition panel / 展陈面板

```powershell
python -m tasks.ab_exhibition_panel
```

If the Windows camera driver changes focus automatically, adjust the focus through its settings dialog before launching the panel. The following optional command opens the DirectShow settings dialog for camera index 1; close the dialog before opening the panel. Focus behaviour is hardware- and driver-dependent.

如果 Windows 摄像头驱动自动改变焦距，可在打开面板前通过驱动设置窗口手动调整。以下可选命令用于打开编号为 1 的摄像头 DirectShow 设置窗口；关闭设置窗口后再启动面板。焦距控制能力取决于具体硬件及驱动。

```powershell
python -c "import cv2; cap=cv2.VideoCapture(1,cv2.CAP_DSHOW); cap.set(cv2.CAP_PROP_SETTINGS,1); cap.release()"
python -m tasks.ab_exhibition_panel
```

### Research experiments / 研究实验

```powershell
python main.py --strategy S1 --trial-id demo_S1_001
python main.py --strategy S2 --trial-id demo_S2_001 --enable-preposition
python main.py --strategy S2 --trial-id demo_S2P_001 --enable-preposition --finish-to-p
```

Use unique trial IDs. S2P is an option of S2, not a separate strategy argument. These commands can move physical robots; they are not simulations.

每次使用唯一实验编号。S2P 通过 S2 的附加参数启用，并非独立策略参数。上述命令会涉及实体机器人运动，不是仿真。

### Individual controllers / 单车控制器

```powershell
python -m tasks.auto_push_circle_stage3129
python test_b_full_auto_handoff_v4_4_drop_optimized.py
```

Only one independent process should own the USB camera at a time. / 同一时刻仅允许一个独立程序占用 USB 摄像头。

## Experiment records / 实验记录

- `code/data/ab_trials/`: research event logs and CSV summaries / 研究实验日志与汇总。
- `code/data/ab_exhibition_trials/`: exhibition JSONL event logs / 展陈运行事件记录。
- `code/data/ab_home_trials/`: standalone return-home experiment records / 独立归位实验记录。
- `research/`: dissertation and experimental interpretation / 论文与实验分析。

Delivery completion and full-cycle completion are distinct outcomes. A failed return home does not necessarily imply a failed delivery. Controller-reported completion should also be distinguished from independently confirmed physical success.

交付完成与完整循环完成是不同指标。归位失败不一定意味着搬运失败；控制器记录的完成状态也应与人工确认的实际交付结果区分。

## Limitations and safety / 局限与安全

This is a supervised research prototype, not a certified autonomous or collision-free system. It relies on a fixed overhead camera, visual calibration, reliable Wi-Fi and bounded motor pulses. Lighting, autofocus, wheel slip, battery condition and magnetic pickup ambiguity can affect reliability. Communication or vision failures may require manual intervention. Never restart movement after an unconfirmed stop; use physical power cutoff when necessary. Support or remove any suspended load before explicitly confirming an empty magnet.

本项目为人工监督下的研究原型，并非经过安全认证的通用自主机器人系统。系统依赖固定顶部摄像头、视觉标定、稳定网络及限时电机脉冲。光照、自动对焦、车轮打滑、电池状态和磁吸验证不确定性均可能影响可靠性。通信或视觉故障可能需要人工干预。停车未确认时不得重新启动，必要时物理断电；确认磁铁为空之前应先支撑或取下悬挂负载。

## Release and reproducibility / 发布与复现

The repository focuses on the final single-block implementation and the research strategies used to investigate coordination. Generated Python caches, temporary debug output and historical calibration backups need not be published. Preserve meaningful experimental records, including unsuccessful trials, separately from temporary diagnostics. Private Wi-Fi credentials should never be committed; configure them locally.

仓库聚焦最终单木块搬运系统及用于研究协作的实验策略。Python 自动缓存、临时调试输出和历史标定备份不必公开；有研究价值的实验记录（包括失败实验）应与临时诊断信息区分并保留。真实 Wi-Fi 凭据不得提交，应在本地配置。

Mechanical and media assets are documented separately from executable code. This release is a research prototype and the cleanup has not been independently revalidated on physical hardware.

机械模型和媒体资料与可执行代码分开整理。本发布版本属于研究原型，整理后的工程尚未独立完成实车复验。

## Author / 作者

**Tanyang Li** — MSc Creative Robotics, University of the Arts London, 2026.

Research, physical prototyping, robot control, coordination experiments and exhibition system development.

研究、实体原型、机器人控制、协作实验与展陈系统开发。
