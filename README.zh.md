<div align="center">

<img src="desktop/build/icon.png" alt="DroneLab 图标" width="180" height="180" />

# DroneLab

## 在灵动的 3D 工作室中试飞、训练并重塑机器人 —— 打开浏览器或 Mac 即可起飞。

<p>
  <a href="README.md">English</a> ·
  <a href="README.zh.md"><strong>简体中文</strong></a>
</p>

<p>
  <a href="https://dronelab-web.lucaf.me/"><img src="docs/assets/badges/studio-zh.svg" alt="在线工作室: dronelab-web.lucaf.me" /></a>
  <a href="https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-universal.dmg"><img src="docs/assets/badges/macos-zh.svg" alt="macOS 应用: Apple Silicon & Intel" /></a>
  <img src="docs/assets/badges/robots-zh.svg" alt="内置机型：105 款仿真机型" />
  <img src="docs/assets/badges/earth-zh.svg" alt="真实世界: 3D 地球取景" />
  <img src="docs/assets/badges/lucia-zh.svg" alt="AI 副驾驶: Lucia" />
</p>

<p>
  <a href="https://dronelab.lucaf.me/"><strong>🌐 项目主页</strong></a> &nbsp;·&nbsp;
  <a href="https://dronelab-web.lucaf.me/"><strong>🚀 打开在线工作室</strong></a> &nbsp;·&nbsp;
  <a href="https://dronelab.lucaf.me/download/"><strong>🍎 下载 Mac 桌面版</strong></a> &nbsp;·&nbsp;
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

- **105 款机器人与无人机** — 从默认的 **Holybro X500 V2** 开始，或在 **Device → Warehouse** 中按运行环境、机型和电机或推进器数量筛选 58 个系列。目录包含 36 个来自上游项目的 3D 网格模型。可在视口中调整部件，也可导入自己的设计。

- **真实地球 3D 飞行场** — 加载真实地形、当地大气条件及带屋顶和庭院的立体建筑。渲染、碰撞与测距共用同一地形表面。陆地机器人会在岸边停下，并可通过地图中已标注的桥面。

- **海洋勘测与训练** — 选择 6 款水面艇或 10 款潜航器。在 **Seafloor** 视图中查看蒙特雷峡谷与挑战者深渊的实测海底地形。潜航训练模拟耐压极限、声纳杂波、低能见度和海洋雪。[海洋仿真指南](docs/MARINE.md)

- **认识你的 AI 副驾驶 Lucia** — 告别繁琐菜单。用中文或英文直接告诉 Lucia 你的想法，她会在视口旁实时为你改装机型、调整天气风速、布置障碍赛道或优化训练目标。

- **拖入你自己的 3D 模型** — 支持直接拖入 URDF、SDF、MJCF、STEP、USD、网格模型或 PX4 配置文件，让你的原创作品立刻在 3D 世界里动起来。

- **本地与 SSH 训练及导出** — 在 Mac 或 SSH 主机上训练，切换到 **Dataset** 查看指标时训练会继续。可导出数据集，或为已配置的伴随计算机导出 ONNX 部署包。[策略部署](docs/ONBOARD.md#run-a-trained-policy-on-a-companion-computer)

- **机载航点任务** — 在伴随计算机上运行轻量的 Python 航点管理器。它跟踪任务进度，记住近期失败的航段，并向本地模型提供已验证的绕行或越顶路线。

---

## ✨ 工作室一览

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-device.png" alt="机型配置与 Lucia AI 面板" width="100%" />
      <br />
      <strong>自由定制你的机型</strong><br />
      <sub>从 105 款机型中选择，在 3D 机型界面点击部件进行定制，或让 Lucia 修改机体。</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-globe.png" alt="3D 互动地球选点" width="100%" />
      <br />
      <strong>飞越地球任意角落</strong><br />
      <sub>在 3D 地球仪上选择城市或海洋场景，也可自行选点，加载地形、海底深度和当地环境条件。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-flight.png" alt="实时 3D 飞行与在线强化学习" width="100%" />
      <br />
      <strong>实时试飞与在线训练</strong><br />
      <sub>随时手动接管，或通过训练就绪检查，为当前机型和场景选择策略与奖励配置。</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-analytics.png" alt="实时数据集与训练分析" width="100%" />
      <br />
      <strong>实时追踪与一键导出</strong><br />
      <sub>实时查看奖励曲线与每一帧飞行数据，一键导出主流训练数据集或可部署模型。</sub>
    </td>
  </tr>
</table>


---

## 🚀 快速开始

直接[打开在线工作室](https://dronelab-web.lucaf.me/)，浏览[项目主页](https://dronelab.lucaf.me/)，或安装桌面应用使用本地仿真引擎。

在 **World → Mission** 中，可在三维场景选点、输入本地坐标，或请 Lucia 设置起点和到达顺序。最后一个航点为终点。训练与数据采集共用经过可通行性检查的路线。

### 安装 Mac 版 DroneLab

**v1.4.3 源码** · [发布说明](docs/releases/v1.4.3.md)

**已发布的 v1.4.2 Mac 安装包** · 适用于 macOS 12 及以上版本 · [发布说明](docs/releases/v1.4.2.md)

**直接下载** &nbsp; [自动下载最新版](https://dronelab.lucaf.me/download/) · [通用版 DMG](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-universal.dmg) · [Apple 芯片版](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-arm64.dmg) · [Intel 版](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-x64.dmg)

打开 DMG，将 **DroneLab** 拖入「应用程序」，再从访达启动。三种方式安装的应用均使用临时签名，尚未经过 Apple 公证，macOS 可能会阻止首次启动。请参阅[校验与首次启动指南](docs/DESKTOP.md)。

**Homebrew**

```bash
brew tap lucialuka/dronelab https://github.com/lucialuka/DroneLab.git
brew install --cask lucialuka/dronelab/dronelab
```

**curl** · 无需管理员权限，安装到 `~/Applications`。[查看安装脚本](scripts/install-macos.sh)。

```bash
curl -fsSL https://raw.githubusercontent.com/lucialuka/DroneLab/v1.4.2/scripts/install-macos.sh | /bin/bash
```

已安装的用户可以在应用内选择 **DroneLab → Check for Updates → Update and Restart** 完成更新，并保留工作区。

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
