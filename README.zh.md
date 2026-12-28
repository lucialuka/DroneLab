<div align="center">

<img src="desktop/build/icon.png" alt="DroneLab 图标" width="180" height="180" />

# DroneLab

## 在灵动的 3D 工作室中试飞、训练并重塑机器人 —— 打开浏览器或 Mac 即可起飞。

<p>
  <a href="README.md">English</a> ·
  <a href="README.zh.md"><strong>简体中文</strong></a>
</p>

<p>
  <a href="https://lucaf.me/DroneLab/"><img src="docs/assets/badges/studio-zh.svg" alt="在线工作室: lucaf.me/DroneLab/" /></a>
  <a href="https://lucaf.me/DroneLab/download/"><img src="docs/assets/badges/macos-zh.svg" alt="macOS 应用: Apple Silicon & Intel" /></a>
  <img src="docs/assets/badges/robots-zh.svg" alt="内置机型：92 款仿真机型" />
  <img src="docs/assets/badges/earth-zh.svg" alt="真实世界: 3D 地球取景" />
  <img src="docs/assets/badges/lucia-zh.svg" alt="AI 副驾驶: Lucia" />
</p>

<p>
  <a href="https://lucaf.me/DroneLab/"><strong>🚀 打开在线工作室</strong></a> &nbsp;·&nbsp;
  <a href="https://lucaf.me/DroneLab/download/"><strong>🍎 下载 Mac 桌面版</strong></a> &nbsp;·&nbsp;
  <a href="docs/assets/dronelab-showcase.gif"><strong>🎬 观看工作室演示</strong></a>
</p>

<br />

<a href="docs/assets/dronelab-showcase.gif">
  <img src="docs/assets/dronelab-showcase.gif" alt="DroneLab 3D 工作室演示" width="100%" />
</a>

<sub><i>挑选机型，旋转 3D 地球前往真实地点，实时试飞并训练自主策略。点击预览图即可打开演示。</i></sub>

</div>

---

## 🔥 为什么你会爱上 DroneLab

- **92 款可直接仿真的机型** — 从 **Holybro X500 V2** 开始，或在 **Device → Warehouse** 中浏览预设机型。完整目录包含 36 个来自上游项目的 3D 网格模型。如果你有自己的设计，或者在这92个类别的基础上做了定制，都可以直接在这个 App 里导入你的设计，或者直接调整现有的无人机/机器人！
<br>
- **真实地球 3D 飞行场** — 在 6 个预设场景中试飞，或加载真实地形及当地大气条件。引擎在积分子步内计算电机响应，并沿机体移动路径检测与薄障碍物的接触。
<br>
- **海洋勘测与水下训练** — 加载 GMRT 多波束覆盖，或运行离线峡谷场景。在 **Seafloor** 视图查看海底地形，再用压力深度、DVL 和声呐观测训练水下航行器。[海洋仿真指南](docs/MARINE.md)
<br>
- **认识你的 AI 副驾驶 Lucia** — 告别繁琐菜单。用中文或英文直接告诉 Lucia 你的想法，她会在视口旁实时为你改装机型、调整天气风速、布置障碍赛道或优化训练目标。
<br>
- **拖入你自己的 3D 模型** — 支持直接拖入 URDF、SDF、MJCF、STEP、USD、网格模型或 PX4 配置文件，让你的原创作品立刻在 3D 世界里动起来。
<br>
- **本地与 SSH 训练及导出** — 在 Mac 或 SSH 主机上训练自主飞行策略。可调整八套奖励配置，在飞行中手动接管，并导出数据集或 ONNX 模型。
<br>
- **机载航点任务** — 在伴随计算机上运行轻量的 Python 航点管理器。它跟踪任务进度，记住近期失败的航段，并向本地模型提供已验证的绕行或越顶路线。

---

## ✨ 工作室一览

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-device.png" alt="机型配置与 Lucia AI 面板" width="100%" />
      <br />
      <strong>1. 自由定制你的机型</strong><br />
      <sub>从 92 款机型中选择，在 3D 机型界面点击部件进行定制，或让 Lucia 修改机体。</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-globe.png" alt="3D 互动地球选点" width="100%" />
      <br />
      <strong>2. 飞越地球任意角落</strong><br />
      <sub>在 3D 地球仪上选择城市或海洋场景，也可自行选点，加载地形、海底深度和当地环境条件。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-flight.png" alt="实时 3D 飞行与在线强化学习" width="100%" />
      <br />
      <strong>3. 实时试飞与在线训练</strong><br />
      <sub>随时手动接管，或通过训练就绪检查，为当前机型和场景选择策略与奖励配置。</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-analytics.png" alt="实时数据集与训练分析" width="100%" />
      <br />
      <strong>4. 实时追踪与一键导出</strong><br />
      <sub>实时查看奖励曲线与每一帧飞行数据，一键导出主流训练数据集或可部署模型。</sub>
    </td>
  </tr>
</table>

```mermaid
flowchart LR
  Robot["在 Warehouse 选择机型"] --> World["在 World 加载地图区域"]
  World --> Seafloor["查看海洋测深数据"]
  Seafloor --> Goals
  World --> Goals["在 Model 设置训练目标和权重"]
  Goals --> Run["启动在线强化学习"]
  Run --> Data["在 Dataset 查看并导出数据"]
  World --> Replay["在仿真中测试航点任务"]
  Replay --> Onboard["通过适配器运行机载航点管理器"]
```


---

## 🚀 60 秒快速起飞

选择最适合你的方式，无需复杂配置，立刻开飞。

### 方式一：浏览器直接体验 *（最快）*

直接打开 **[lucaf.me/DroneLab/](https://lucaf.me/DroneLab/)**，无需任何安装，立刻在浏览器中试飞默认 X500 无人机。

### 方式二：原生 Mac 桌面应用 *（本地高性能推荐）*

支持 macOS 12 及以上系统，内置独立仿真引擎。下载后拖入**应用程序**文件夹即可启动。

源码版本 **v1.4.0** · [发布说明](docs/releases/v1.4.0.md)

[下载最新版 macOS 安装包](https://lucaf.me/DroneLab/download/)，支持 Apple 芯片和 Intel 芯片。

| Mac 芯片架构 | 最新已发布安装包 |
| :--- | :--- |
| **Apple Silicon** (`M1 / M2 / M3 / M4`) | [下载 arm64](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) |
| **通用版** | [下载通用版](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-universal.dmg) |
| **Intel** (`x64`) | [下载 x64](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) |

<details>
<summary><strong>macOS 首次启动</strong></summary>

发布说明列出了安装包的签名信息。如果 macOS 要求确认首次启动，请核对发布版本及校验值，然后在「隐私与安全性」中确认。

更多桌面端说明与安装包校验信息见 [`docs/DESKTOP.md`](docs/DESKTOP.md)。
</details>


---

## 🎮 飞行快捷键速查

打开工作室后，点击顶部 **Start Preview**（或直接按 `M`）即可接管飞行：

| 按键 | 功能 | 按键 | 功能 |
| :--- | :--- | :--- | :--- |
| `W` `A` `S` `D` / 方向键 | 俯仰与横滚 | `M` | 切换手动控制 |
| `Q` / `E` | 左右偏航 | `H` | 悬停保持 |
| `Space` / `Shift` | 上升 / 下降 | `R` | 重置本轮飞行 |
| `B` | 触发飞行故障/突发事件 | — | — |

---

## 🤖 随时向 Lucia 提问

Lucia 位于工作室右侧面板。她可以在本地处理常用工作室命令。默认的免费请求通过 LucaGate 发送，你也可以使用自己的 API 密钥，请她解答开放式问题。试试对她说：

> *“设计一台配 4S 电池的轻量化 5 寸穿越机。”*  
> *“把天气改成大雾，并加上 8 m/s 的侧风。”*  
> *“搭建一条有 20 个障碍物的绕桩赛道。”*

你可以自由决定 Lucia 的操作权限：
- **Plan（规划模式）** — 先列出修改步骤，等你确认后再执行。
- **Auto（自动模式）** — 直接完成场景与机型调整；涉及启动训练或清空数据前会先征求确认。
- **Full Auto（全自动模式）** — 无需逐项确认，直接执行全部操作。

---

## 📚 了解更多与参与贡献

想从源码运行 DroneLab、跑自动化测试，或者一起提交新功能与修复？非常欢迎你的加入！

- **贡献指南与源码本地运行：** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)
- **Mac 桌面端说明：** [`docs/DESKTOP.md`](docs/DESKTOP.md)
- **在线部署指南：** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- **仿真到实物基准测试：** [`docs/SIM2REAL.md`](docs/SIM2REAL.md)
- **机载航点管理器：** [安装与集成](docs/ONBOARD.md)
- **MCP 设置：** [`docs/MCP.md`](docs/MCP.md)
- **系统架构说明：** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

<div align="center">
  <br />
  <sub>喜欢 DroneLab 吗？欢迎去 <a href="https://github.com/lucialuka/DroneLab">GitHub</a> 点一颗 ⭐，并分享你的飞行作品！</sub>
</div>

## Star 历史

<a href="https://www.star-history.com/?repos=lucialuka%2Fdronelab&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=lucialuka/dronelab&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=lucialuka/dronelab&type=date&legend=top-left" />
   <img alt="Star 数量历史图表" src="https://api.star-history.com/chart?repos=lucialuka/dronelab&type=date&legend=top-left" />
 </picture>
</a>
