<!-- readme-skill:begin hero -->
# DroneLab

[English](README.md) · [中文](README.zh.md)

在 3D 工作室里飞行、训练并改机器人。选一台机器，放进一个世界，看它动起来。

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![Three.js](https://img.shields.io/badge/Three.js-000000?style=flat-square&logo=three.js&logoColor=white)
![Electron](https://img.shields.io/badge/Electron-47848F?style=flat-square&logo=electron&logoColor=white)

可直接阅读“打开工作室”、“第一次飞行”或“下一步”。
<!-- readme-skill:end hero -->

<!-- readme-skill:begin showcase -->
## 演示

打开 [托管工作室](https://dronelab-web.lucaf.me) 即可在浏览器里飞默认的 X500，或下载下方的 Mac 应用。桌面安装包仍放在 [GitHub Releases](https://github.com/lucialuka/DroneLab/releases)。
<!-- readme-skill:end showcase -->

<!-- readme-skill:begin audience -->
## 这适合你吗

适合。如果你想飞一台机器人、换一个世界、训练策略，或让 Lucia 改场景，就可以从这里开始。用浏览器或 Mac 应用都能进入工作室。不必先读引擎内部实现。

除非你要从本仓库在本地运行，否则可以跳过源码安装。
<!-- readme-skill:end audience -->

<!-- readme-skill:begin try-the-studio -->
## 打开工作室

按你的设备选一条路径。

### 在线工作室

打开 [https://dronelab-web.lucaf.me](https://dronelab-web.lucaf.me)。这是浏览器路径上的在线工作室。不用安装，也不用在本地起服务。

### Mac 应用

DroneLab 提供原生 macOS 应用，支持 Apple Silicon（`arm64`）和 Intel（`x64`），系统要求 macOS 12 或更高。下载后拖到“应用程序”并打开。应用会自己启动引擎。

| Mac | 下载 |
| --- | --- |
| Apple Silicon（`arm64`） | [DroneLab-macOS-arm64.dmg](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) |
| Intel（`x64`） | [DroneLab-macOS-x64.dmg](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) |

校验和与说明见 [GitHub Releases](https://github.com/lucialuka/DroneLab/releases)。如果 Gatekeeper 拦截未签名构建，请右键应用并选择 **Open**，或运行：

```bash
xattr -dr com.apple.quarantine /Applications/DroneLab.app
```

更多 Mac 说明：[`docs/DESKTOP.md`](docs/DESKTOP.md)。
<!-- readme-skill:end try-the-studio -->

<!-- readme-skill:begin first-flight -->
## 第一次飞行

工作室会停在 **Device** 标签。默认机器人是 Holybro X500 V2。默认世界是 Alpine Canyon and River。

1. 留在 **Device**，继续用默认机器人，或从目录里换一台。
2. 打开 **World**。继续用 Alpine Canyon，换一个预设，或打开 3D 地球和地图选择器。
3. 点击顶栏的 **Start Preview**，或按 `M` 进入手动控制。
4. 开始飞。按 `R` 重置这一回合。

| 按键 | 作用 |
| --- | --- |
| `W` `A` `S` `D` 或方向键 | 俯仰和滚转 |
| `Q` `E` | 偏航 |
| `Space` / `Shift` | 上升 / 下降 |
| `M` | 开关手动控制 |
| `H` | 悬停保持 |
| `R` | 重置回合 |
| `B` | 触发一次事件 |

3D 视口在工作室中央。工作室连上之后，实时遥测会出现。
<!-- readme-skill:end first-flight -->

<!-- readme-skill:begin capabilities -->
## 你能做什么

- **飞真实机型。** 目录里有 25 台机器人：多旋翼、VTOL、固定翼、地面车、四足、人形，以及一台水下 ROV。
- **换世界。** 使用六个内置场地，或从地球选择器生成一个真实地点。
- **导入自己的模型。** 把 URDF、SDF、MJCF、网格、STEP、USD 或 PX4 文件放到 Device，或交给 Lucia。
- **在工作室里训练。** 运行 PPO、SAC、TD3 或 BC / DAgger，再查看实时数据集。
- **问 Lucia。** 她可以在右侧面板改机器人、世界，以及控制或训练设置。
<!-- readme-skill:end capabilities -->

<!-- readme-skill:begin workflow -->
## 一次使用怎么走

打开工作室，选机器人和世界，然后飞行、训练，或让 Lucia 改场景。

```mermaid
flowchart TD
    A[打开工作室] --> B[在 Device 里选机器人]
    B --> C[选择世界]
    C --> D[用键盘飞行]
    D --> E[在 Train 标签训练]
    E --> F[查看 Dataset]
    C --> G[让 Lucia 修改]
    G --> D
```
<!-- readme-skill:end workflow -->

<!-- readme-skill:begin lucia -->
## 问 Lucia

Lucia 在右侧面板。可以试试“Make it foggy with 8 m/s wind”，或“Build a slalom course with 20 obstacles.”

| 模式 | 会发生什么 |
| --- | --- |
| Plan | 她先提出步骤。你运行计划之前，什么都不会改。 |
| Auto | 她会直接修改，并在训练或删除数据前询问。 |
| Without permission | 她会执行每个动作，不再询问。 |

没有自己的密钥时，Lucia 可以使用免费的 DroneLab 中继。你也可以在连接设置里添加密钥或登录。如果连不上模型，她会退回到直接命令。
<!-- readme-skill:end lucia -->

<!-- readme-skill:begin local-run -->
## 从源码运行

当你已经克隆仓库，并想在自己的机器上打开工作室时，走这条路径。

在本地环境准备好之后，于仓库根目录运行：

```bash
cp .env.example .env
chmod +x start.sh
./start.sh
```

`.env` 里的密钥是可选的。然后打开：

- 工作室：[http://127.0.0.1:5173](http://127.0.0.1:5173)
- 健康检查：[http://127.0.0.1:8420/api/health](http://127.0.0.1:8420/api/health)

`start.sh` 需要 `backend/.venv` 和前端依赖。完整安装、测试和贡献规则见 [`CONTRIBUTING.md`](CONTRIBUTING.md) 与 [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)。
<!-- readme-skill:end local-run -->

<!-- readme-skill:begin where-next -->
## 下一步

- Mac 应用说明：[`docs/DESKTOP.md`](docs/DESKTOP.md)
- 在线部署说明：[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- 引擎与工作室地图：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- 真实场景约定：[`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)
- 参与贡献：[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)
<!-- readme-skill:end where-next -->
