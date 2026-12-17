# Ch 03 — 视觉语言：景别、构图、光线、色彩与镜头

> **目标**：把“电影感”“高级感”这类空泛形容拆成可执行的视觉变量——景别、机位、焦距与景深、构图、光位与光质、色彩、质感与年代；学完你能把脑中的画面翻译成提示词、参考图与分镜表，并用一张镜头设计工作表检查每个镜头。

> **说明**：本章术语来自摄影与电影摄影的通行惯例，不同教材的分类略有出入。正文中的提示词示例用于说明如何把视觉意图写成文本；生成结果随模型、版本、参考图与参数变化，未逐条实测，不承诺固定输出。工具功能以当前官方文档为准。

---

## 为什么需要这个？

只对模型说“电影感”，它只能用训练数据里平均的“电影感”来填：居中构图、浅景深、青橙调色、过亮的脸。你想要的是具体的那个镜头，不是所有电影镜头的平均值。

摄影指导和分镜师靠一套可操作的词汇沟通：景别决定信息量与情绪距离；机位决定权力关系与不安感；焦距和景深决定空间压缩与背景信息量；构图决定视线落点；光线决定立体感与时间；色彩决定情绪与连续性。AI 生成模型从海量“图像—文字”对里学习，这些视觉词正是图注中最常见的内容。你不必成为专业摄影师，但需要用模型能回应的变量说话，而不是用抽象评价词许愿。

视觉语言还服务于连续性：系列角色图、三镜头分镜、30 秒短片要在景别、光向、色彩上像同一个世界；没有词汇表，就无法检查“为什么第 2 镜和第 1 镜不像同一场戏”。Ch 02 给了提示词骨架，本章往每个槽位里填值；Ch 04 解释模型如何消费这些词；Ch 07–09 讲角色、风格与构图控制；Ch 12 把单个镜头组织成分镜。

## 先建立直觉

把镜头想成摄影指导取景器里的几组旋钮：离主体多远（景别）、机位多高、斜多少（角度）、用什么镜头（焦距/景深）、主体摆在画面哪里（构图）、灯从哪来、多硬（光）、整体偏什么色（色彩）、像什么年代和介质（质感）。

```
故事节拍：她意识到对方不会来了
   ▼
景别 中近景 | 机位 平视 | 镜头 85mm f/2 | 构图 右三分线
光位 侧逆光 | 色彩 青蓝+琥珀 | 质感 35mm 胶片
   ▼ 翻译成文字 / 参考图
提示词 + 参考图 + 参数 ──► 生成 4 张 ──► 对照验收清单
```

两个心态先立住：**视觉词是约束，不是装饰**（每加一个词都在收窄采样空间，具体、可观察、彼此兼容的词才有控制力）；**先定信息和情绪，再定参数**（这个镜头要让观众知道什么、感到什么，决定了景别与光线，不要从“我要 85mm”倒推）。

## 景别：镜头离主体多远

景别（shot size）由主体在画面中的占比决定。下表采用最常见的分组，其他教材的切分点可能差半个身位。

| 景别 | 英文 | 画面包含 | 叙事用途 | 提示词锚点 |
|---|---|---|---|---|
| 大远景 | Extreme Wide (EWS) | 环境为主，人物极小 | 地点、规模、孤立感 | extreme wide shot, tiny figure in landscape |
| 远景 | Wide / Long Shot (WS) | 人物全身 + 较多环境 | 动作与空间关系 | wide shot, full body, environmental context |
| 全景 | Full Shot (FS) | 头顶到脚底 | 服装、姿态、动作 | full shot, head to toe |
| 中景 | Medium Shot (MS) | 腰部以上 | 对话、手势、动作 | medium shot, waist up |
| 中近景 | Medium Close-Up (MCU) | 胸部以上 | 表情 + 少量环境 | medium close-up, chest up |
| 特写 | Close-Up (CU) | 头部或面部 | 情绪、反应 | close-up, face fills frame |
| 大特写 | Extreme Close-Up (ECU) | 眼睛、手、道具局部 | 关键细节、紧张感 | extreme close-up, eye, detail |

```
大远景   远景    中景    中近景   特写    大特写
[·  ]   [ █ ]   [ ██ ]  ─────►   [███]   [ ◉ ]
环境多 <------------------------------------> 信息少
距离远 <------------------------------------> 距离近 / 情绪强
```

- 景别词有滑动：`medium shot` 可能给出大腿以上或胸以上，用 `waist up`、`head and shoulders`、`head to toe` 锚定；一个镜头只选一个景别。
- 景别与画幅共同作用：9:16 竖屏里大远景人物更小、环境更多；16:9 更适合中景与环境并置。
- 连续镜头用景别递进：远景建立 → 中景关系 → 特写情绪；连切三个同景别镜头会失去节奏差。
- 示例：`Wide shot, a lone woman in a grey trench coat at a convenience store entrance, small figure against the glowing storefront`；收紧一档：`Medium close-up, the same woman under the awning, looking at her phone, warm light from inside, rainy background`；再收紧：`Extreme close-up on her eyes, phone screen reflected in them`。

## 机位与角度

机位（camera placement）与角度（angle）决定观众如何看待主体。同一个景别，角度不同，权力关系和情绪可以完全相反。

| 角度 | 英文 | 视觉效果 | 常见用途 | 提示词 |
|---|---|---|---|---|
| 平视 | eye level | 中性、平等、客观 | 对话、纪实 | eye-level shot, neutral perspective |
| 低机位仰拍 | low angle | 主体高大、强势、压迫 | 英雄、威胁、权力 | low angle, camera below eye level looking up |
| 高机位俯拍 | high angle | 主体渺小、脆弱、被审视 | 无助、监视、命运 | high angle looking down at the subject |
| 顶拍 | overhead / top-down | 格局、秩序、几何感 | 桌面、房间、群体 | top-down overhead shot, bird's-eye view |
| 过肩 | over-the-shoulder | 对话关系、代入感 | 对峙、谈话 | over-the-shoulder shot, foreground shoulder |
| 荷兰角 | Dutch angle | 失衡、不安、危险 | 惊悚、失控 | tilted Dutch angle, canted horizon |
| 主观视角 | POV | 代入角色视线 | 发现、窥视 | POV shot, seen through the character's eyes |

- 机位高度与角度要一起说：`low angle` 暗示相机低于主体、向上看；只写 `low camera` 有时会被读成低机位平拍。
- 不追求精确度数。模型不是物理相机，`15°` 只是倾向；写 `slightly below eye level, looking up` 更稳。
- 对比——差：`cinematic angle, dramatic`；好：`low angle shot, camera slightly below eye level, looking up at the woman, the storefront looming behind her`。
- 角度与景别要互相服务：仰拍配大远景容易让主体消失；俯拍配中近景更容易读出脆弱感。

## 镜头、焦距与景深

焦距（focal length）决定视角与透视。下表按 35mm 全画幅等效焦距划分：

| 焦距 | 视角与透视 | 常见用途 | 提示词 |
|---|---|---|---|
| 广角 16–35mm | 视野宽，近大远小夸张，纵深强 | 环境、空间、群像 | 24mm wide-angle lens, dramatic perspective |
| 标准 40–58mm | 接近人眼，透视自然 | 对话、纪实、通用 | 50mm lens, natural perspective |
| 中长焦 85–135mm | 空间压缩，人物突出，背景显得更近 | 人像、特写、情绪 | 85mm portrait lens, compressed background |
| 长焦 200mm+ | 强压缩，远距观察感 | 偷窥、体育、压缩风景 | telephoto lens, strong background compression |

焦距的视角必须结合传感器尺寸（全画幅、APS-C、手机小底）才有意义。AI 模型通常不懂等效换算，只把 `85mm` 关联到“人像、背景虚化、空间压缩”的视觉模式，把 `24mm` 关联到“广角、夸张透视”。把它当风格线索，不要当光学模拟。

景深（depth of field, DoF）是画面中清晰的范围，由光圈、焦距、主体距离和传感器尺寸共同决定：

- 浅景深：`shallow depth of field, f/1.8, background softly blurred, creamy bokeh`
- 深景深：`deep focus, f/11, everything sharp from foreground to background`

```
广角 24mm：[近][主体][远]            长焦 85mm：[近] [主体] [远]（空间压扁）
浅景深 f/1.8：[主体清晰]XX[背景糊]    深景深 f/11：[主体清晰XXXXXX背景清晰]
                      焦平面
```

- 提示词示例：`medium close-up, 85mm lens, f/2, shallow depth of field, background softly blurred`。
- 风险：镜头词冲突，如 `macro close-up` 配 `wide-angle landscape`；浅景深会抹掉背景信息，叙事需要环境时改用中景或深景深。微距（macro）与特写（close-up）不是同一回事，但模型常混用。

## 构图：把视线放到该去的地方

构图（composition）决定观众先看哪里、视线怎么移动。四个最常用的工具：三分法、引导线、负空间、对称。

```
三分法：● 在交点            引导线：线条指向 ●
+---+---+---+               ╲
|   |   | ● |                ╲   ●
+---+---+---+                 ╲
负空间：周围留空            对称：居中镜像
+---------+                 +---------+
|    ●    |                 |  |  ●  |  |
+---------+                 +---------+
```

- **三分法（Rule of Thirds）**：横竖各分三等份，主体放在交点或线上，地平线放在上或下三分之一线。提示词要说明位置与视线：`rule of thirds, subject on the left third, looking into the open space on the right`。三分法是经验法则，不是定律；对称与居中同样有力，但必须写明，因为模型默认偏爱居中。
- **引导线（Leading Lines）**：用道路、栏杆、走廊、光线或雨伞边缘把视线引向主体，如 `leading lines of the wet sidewalk converging toward the woman at the store entrance`。
- **负空间（Negative Space）**：主体周围留出大片空（墙、天空、水面、虚化背景），制造孤立、留白或压迫，如 `subject on the right third, large negative space of grey wall on the left`。负空间也是字幕和标题的安全区，竖屏短视频尤其常用。
- **对称（Symmetry）**：主体居中、左右镜像或重复结构，带来秩序、仪式、禁锢或冷感，如 `symmetrical composition, centered subject, centered doorway`。
- 其他工具按需加入：前景框架（`shot through a doorway, dark foreground framing`）增加纵深与窥视感；紧凑裁切（`tight framing, subject fills the frame`）增加压迫；重复图案（`repeating windows, rhythmic pattern`）制造秩序。一个镜头保留一个主要构图意图。

## 光线：方向、性质与影调

光线是单变量实验里回报最高的变量之一。把“光”拆成三组：方向（从哪来）、性质（硬还是软）、影调（高调还是低调）。

**三点布光**：主光（key light）是主要照明，决定阴影方向；辅光（fill light）减弱主光留下的阴影，控制反差；轮廓光或背光（rim light / backlight）从主体后方勾出边缘，把主体从背景里分离。

```
        [轮廓光 / 背光]
              ↓
   背景 ──── [主体] ──── 背景
          ↗     ↑     ↖
      [主光 key] [摄影机] [辅光 fill]
      (前侧 45°)          (较弱，补阴影)
```

| 光位 | 视觉效果 | 情绪与用途 | 提示词 |
|---|---|---|---|
| 正面光 frontal | 阴影少、平、清晰 | 产品、纪实、平坦 | soft frontal lighting, even illumination |
| 侧光 90° side | 明暗各半，立体感强 | 戏剧、性格、悬疑 | hard side light, half the face in shadow |
| 逆光/侧逆光 backlight | 轮廓发亮，背景压暗 | 分离主体、神秘、电影感 | warm rim light from behind, silhouetted edges |
| 顶光 overhead | 眼窝与鼻下阴影重 | 压迫、审讯、正午 | harsh overhead light, deep eye shadows |
| 底光 underlight | 反常、诡异 | 恐怖、反派 | underlighting from below, eerie shadows |

自然光时间也有固定观感：golden hour（暖、低角度、长影）、blue hour（冷蓝、均匀天光）、阴天（柔光、低反差）、窗边光（方向明确且柔和）。**光质**：硬光（hard light）的光源相对主体小（直射阳光、裸灯泡、闪光灯），阴影边缘锐利、反差高、质感强；软光（soft light）的光源相对主体大（阴天、窗边漫射、柔光箱），阴影边缘渐变、反差低、皮肤柔和。提示词写成可观察的结果更稳：`hard direct sunlight, crisp shadows` 对比 `soft diffused window light, gentle shadow transitions`。

**影调**：

| 影调 | 画面 | 反差 | 情绪 | 提示词 |
|---|---|---|---|---|
| 高调 high key | 大面积亮部、少阴影 | 低 | 明快、洁净、商业、喜剧 | high-key lighting, bright airy, minimal shadows |
| 低调 low key | 大面积暗部、局部亮 | 高 | 压抑、神秘、孤独、犯罪 | low-key lighting, deep shadows, single light source |
| 中间调 | 明暗均衡 | 中 | 日常、纪实、自然 | natural lighting, balanced exposure |

同一场景的两种影调：`bright airy convenience store, high-key soft lighting, pale colors, minimal shadows` 与 `dark rainy night, low-key lighting, single warm light spilling from the store door, deep blue shadows`。一个镜头选一个主光方向、一个光质、一个影调；`soft light`、`harsh shadows`、`no shadows` 同时写就是自相矛盾。

## 色彩：色相、色温、饱和度与对比

色彩拆成四件事：调色盘（色相组合）、色温（冷暖）、饱和度、对比度与明度。

- **互补色**：色轮对面，如青蓝+橙、红+绿；对比强、戏剧性强。青橙是电影调色的俗套，但仍然好读。
- **类似色**：相邻色，如蓝—青—绿；和谐统一，适合建立场景色。
- **单色**：一个色相加明暗变化；克制、冷酷或怀旧。
- **中性+点缀色**：大面积中性色加一个小面积高饱和色（红伞、黄外套），用来指定视线落点。
- **色温**（Kelvin 近似）：2700–3200K 钨丝灯偏暖黄；5000–5500K 正午日光接近中性；6500K 以上阴天或冷蓝。记相对关系即可：暖=橙黄，冷=蓝青。
- **饱和度与对比**：高饱和高对比带来刺激与商业感；低饱和低对比带来克制与忧郁；粉彩（pastel）是低饱和加高亮。

关键习惯：把颜色绑定到具体元素，而不是写空泛的调色口号。差：`teal and orange color palette`；好：`warm amber light from the store interior against deep teal-blue shadows on the wet street, muted skin tones`。

| 方案 | 观感 | 适用 | 风险与提示词 |
|---|---|---|---|
| 青橙互补 | 电影感、冷暖对比 | 夜戏、动作、商业 | 容易俗套；`amber practicals vs teal shadows` |
| 类似色 | 统一、沉浸 | 建立场景、回忆 | 可能单调；`desaturated blue-cyan palette` |
| 单色 | 克制、压迫 | 惊悚、悲剧、极简 | 缺层次；`monochromatic cold blue, tonal contrast` |
| 中性+点缀 | 视线集中 | 产品、角色、海报 | 点缀色只留一个；`muted grey-green scene with a single red umbrella` |
| 粉彩低饱和 | 温柔、怀旧、干净 | 日常、青春、治愈 | 容易发灰；`pastel palette, soft contrast, milky highlights` |

同一场戏的不同镜头要保持主色与色温方向。调色可以在后期统一（Ch 20），但生成时差异过大，后期救不回来。

## 质感、年代与媒介

风格槽位里最容易被低估的是质感（texture）与媒介（medium）。它们决定画面“像什么材料做的、像哪个年代拍的”。

| 维度 | 常见选项 | 提示词 | 注意 |
|---|---|---|---|
| 摄影介质 | 数字干净、35mm 胶片、中画幅、拍立得 | clean digital photography / 35mm film grain / medium format portrait | 胶片词常捆绑颗粒、低对比、暖色 |
| 年代 | 1970s、1990s、Y2K、复古未来 | 1970s Kodachrome photograph, 1990s VHS screenshot, Y2K aesthetic | 年代词会一起改服装、发型、色彩 |
| 画风媒介 | 写实、油画、水彩、黑白漫画、3D 渲染、黏土 | oil painting with visible brushstrokes, watercolor illustration, claymation still | 与写实类词冲突 |
| 材质细节 | 湿沥青、金属、棉布、皮肤、玻璃 | wet asphalt reflecting neon, matte cotton fabric, natural skin texture | 材质词是可信度的主要来源 |

同一场景的三种媒介：纪实 `documentary photograph, 35mm film grain, muted colors, natural skin texture, wet asphalt`；绘画 `oil painting, visible brushstrokes, thick impasto, muted teal and amber palette`；3D `clean 3D render, soft global illumination, stylized characters, smooth surfaces`。

品牌名（某型号胶片、某渲染器）是统计关联，不是物理保证，部分平台还会屏蔽品牌词。写“35mm 胶片颗粒、柔和的高光滚降、轻微暗角”，比只写品牌名更可控。年代与媒介词是“打包变量”：`cyberpunk` 会一起带来霓虹、雨夜、高对比、紫青、密集招牌、宽银幕感；要控制就拆开写。

## 底层机制：模型如何“读懂”镜头语言

```
训练图文对（图注：wide shot, 85mm, golden hour, low angle …）
        │
        ▼
文本编码器学到：词序列 ↔ 视觉统计模式（构图、明暗、色调、模糊、颗粒）
        │
        ▼
生成时：文本 token ──交叉注意力──► 画面空间区域 ──► 概率性倾向（不是物理相机）
```

1. **镜头词是统计线索，不是光学模拟**。模型没有焦距、光圈或传感器；`85mm` 和 `f/2` 只是让“人像、背景虚化、空间压缩”的模式更容易出现，`f/1.8` 不会真的计算景深。
2. **图注噪声导致词义漂移**。训练数据里的 `cinematic`、`movie still` 标注不一致，同一个词在不同模型里可能偏向不同调色与构图；“电影感”的平均值通常是浅景深、青橙、居中。
3. **构图词比镜头词弱**。CLIP 系模型对左右空间关系和属性绑定的编码较弱（Ch 02 的 T2I-CompBench 就在测这个）。`subject on the left third` 比 `rule of thirds` 具体，但精确构图仍要靠参考图与 ControlNet（Ch 09）。
4. **模型有默认偏置**：居中、对称、正面、明亮、饱和、浅景深、好看的光。你要偏一点，就明确写出来；想拍“不好看但真实”的画面，更要把光线与质感写具体。
5. **画幅改变构图**：16:9 或 2.39:1 适合环境与关系；9:16 适合人物、纵深与移动端；1:1 迫使居中或紧凑裁切。生成前先定画幅。
6. **参考图补文字之短**：文字擅长描述“什么、怎么拍”，参考图擅长固定“长什么样、颜色关系、布局”。角色参考、风格参考、构图控制分别解决不同问题，Ch 07–09 展开。

## 进一步用法：把视觉意图翻译成提示词与参考图

翻译流程：先用一句自然语言写意图（谁、在哪、发生什么、观众该感到什么）；拆成视觉变量（景别、角度、镜头/景深、构图、光、色、质感）；每个变量选一个值，写成可观察的词，不堆同义词也不制造冲突；决定哪些交给文字、哪些交给参考图；生成 4 张，对照验收清单，只改一个变量进入下一轮。

```
意图句 → 视觉变量表 → 提示词 + 参考图 + 参数 → 生成 4 张 → 对照验收 → 只改一个变量
```

参考图的四种用途，不要混为一谈：

| 参考类型 | 固定什么 | 典型手段 | 对应章节 |
|---|---|---|---|
| 角色参考 | 脸、发型、服装与身份 | 角色卡、IP-Adapter、角色 LoRA | Ch 07 |
| 风格参考 | 媒介、笔触、颗粒、调色 | 风格参考图、风格 LoRA、图像提示 | Ch 08 |
| 构图参考 | 主体位置、透视、轮廓 | ControlNet（depth/canny/pose）、图生图 | Ch 09 |
| 色板/氛围参考 | 主色、对比、光感 | 色板、moodboard、调色描述 | 本章 + Ch 20 |

参考图不是提示词的替代品：它控制“看起来像”，但不一定理解“谁在做什么、为什么”。文字定内容与关系，参考图定外观、风格与布局，两者分工。

### 三镜头分镜示例

场景：凌晨 1 点，便利店门口。女孩刚挂掉电话，等的人没有来。

```
镜头 1：大远景 / 环境       镜头 2：中近景 / 关系       镜头 3：大特写 / 情绪
+--------------------+      +--------------------+      +--------------------+
| 雨夜街道   便利店  |      |   玻璃门  暖光     |      |   眼睛 / 手机屏幕  |
| [女孩很小]  暖光   |      | [女孩侧脸]→看向画外|      |  雨滴反光  冷蓝    |
| 湿地反光  大片暗部 |      | 冷蓝背景  暖色轮廓 |      |  暖色高光  深阴影  |
+--------------------+      +--------------------+      +--------------------+
 28mm 广角 / 深景深           50mm / f/2 浅景深            85mm 微距 / 极浅景深
```

| 镜头 | 景别/角度 | 镜头/景深 | 构图 | 光与色 | 提示词要点 |
|---|---|---|---|---|---|
| 1 | 大远景，平视略高 | 28mm，深景深 | 便利店在右三分线，女孩在左三分线，中间大片湿街负空间 | 店内暖光溢出，冷蓝夜色，无强主光；青蓝+琥珀 | wide shot, 28mm, deep focus, small figure at left third, glowing storefront on right, wet street negative space |
| 2 | 中近景，平视 | 50mm，f/2，浅景深 | 女孩在右三分线，侧脸看向画外左侧，背景虚化成光斑 | 店内暖光作侧逆/轮廓光，手机冷光作弱辅光；肤色保留暖调 | medium close-up, 50mm, f/2, profile looking frame left, warm rim light from store, cool phone glow, rainy bokeh |
| 3 | 大特写，平视略低 | 85mm 微距，极浅景深 | 眼睛位于中心偏左，手机屏幕占右下 | 低调，暖色高光在瞳孔，冷蓝环境；深蓝阴影+琥珀高光 | extreme close-up on eyes, phone reflection, low-key, rain droplets on glass, shallow focus, 35mm film grain |

连续性检查：三个镜头保持同一光向（暖光都从画面右侧的店门方向来）、同一色彩关系（冷蓝阴影+暖琥珀光源）、同一质感（35mm 胶片颗粒）；景别逐级收紧，情绪逐步靠近——镜头 1 交代“她在哪、多孤单”，镜头 2 交代“她在等、等不到”，镜头 3 压到“她意识到了”。镜头 2 的视线朝画外左侧，镜头 3 保持同一视线方向，避免跳轴（180° 规则在 Ch 15 展开）。

### 常见坏提示词与修正

| 坏写法 | 问题 | 改成 |
|---|---|---|
| `cinematic lighting, beautiful` | 全是主观评价，没有变量 | `low-key lighting, warm rim light from the right, cool blue shadows, 35mm film grain` |
| `a pretty girl` | 没有具体外观与动作 | `a young woman in a grey trench coat, tired expression, looking down at her phone` |
| `wide-angle macro close-up` | 光学冲突 | 选一个：`24mm wide environmental shot` 或 `100mm macro close-up` |
| `cold tone` | 太笼统，不知冷在哪 | `teal-blue shadows on the wet street, warm skin tones preserved` |
| `cyberpunk` | 一个词打包十几种变量 | 拆开：`rainy night, neon signage, magenta and cyan palette, high contrast, wide-angle` |
| `rule of thirds` | 没说主体放哪 | `subject on the left third, looking into negative space on the right` |
| `8k, masterpiece, hyper detailed` | 空洞质量词 | 写具体材质与光：`wet asphalt reflections, fabric texture, soft highlight roll-off` |

## 镜头设计工作表（Shot-Design Worksheet）

每个镜头开工前填一份，复制到分镜表或文档里：

```
镜头编号/时长：                叙事功能（让观众知道/感到什么）：
主体与动作：                   景别：           机位/角度：
焦距/景深：                    构图（主体位置、前景、负空间、视线方向）：
主光/辅光/轮廓光：             光质（硬/软）：  影调（高/中/低 key）：
色彩（主色/辅色/点缀/色温）：  质感与年代：     画幅比例：
参考图（角色/风格/构图/色板）： 正向提示词：     负向提示词：
参数（模型、seed、尺寸、步数、CFG）：
验收清单（生成后逐项打勾）：
```

填好的示例（对应上表镜头 2）：

```
镜头 S02 / 3 秒：等待与失落
主体：年轻女性，灰色风衣，侧脸低头看手机
景别/机位：中近景 / 平视        焦距/景深：50mm，f/2，浅景深
构图：人物右三分线，侧脸朝画外左，背景虚化成雨夜光斑
光：店内暖光作侧逆/轮廓光，手机冷光作弱辅光；柔光；中间偏低 key
色彩/质感：青蓝阴影 + 琥珀暖光，肤色偏暖；35mm 胶片颗粒，轻微暗角
画幅/参考：16:9；角色卡（Ch 07）、场景风格帧（Ch 08）
提示词：medium close-up, profile looking frame left, warm rim light from the
store behind, cool phone glow, rainy bokeh background, 50mm, f/2, shallow
depth of field, 35mm film grain
负向/参数：text, watermark, extra fingers | 模型 A，seed 20260102，28 步，CFG 6
验收：视线朝左？暖光在右后方？背景有雨夜光斑？景别是胸上？肤色自然？
```

---

## 对比与取舍

| 方案 | 优点 | 缺点 | 适用情境 |
|---|---|---|---|
| 长焦 / 浅景深 | 主体突出、背景干净、情绪浓 | 丢失环境信息，连续镜头容易“漂” | 人物特写、情绪镜头 |
| 广角 / 深景深 | 交代环境、空间关系清楚、纵深强 | 主体变小，边缘易畸变 | 开场建立、复杂空间、群像 |
| 风格 / 年代词打包 | 一句话快速定调 | 变量耦合，难修改 | 前期探索、moodboard |
| 拆成具体视觉变量 | 可控、可归因、可复用 | 写得慢，需要词汇量 | 正式分镜、连续性项目 |
| 文字提示 | 灵活、低成本、可版本管理 | 空间与身份控制弱 | 概念探索、单镜头 |
| 参考图 / ControlNet | 布局、身份、风格更稳 | 需要素材与工具链，调整成本高 | 角色卡、系列镜头、精确构图 |

---

## 踩雷集锦

1. **用抽象形容词代替视觉变量**：`cinematic`、`高级感`、`氛围感` 没有可观察的指标，模型只能回落到训练集平均值（居中、浅景深、青橙、磨皮）。改成景别、光位、光质、色板、材质的具体组合。
2. **把镜头术语当物理引擎**：写 `f/1.4, 14mm` 又要求“背景压缩、人物突出”，或者写精确的 `17.5°`。模型只把焦距和光圈当统计线索；写清可观察的结果（背景虚化、空间压缩、低机位向上看）比堆数字稳。
3. **风格 / 年代词打包过多变量**：`cyberpunk`、`Y2K`、`Wes Anderson style` 一次改动色彩、服装、构图、镜头与质感，出问题时无法定位。先拆成变量；确实需要整体风格时再作为最后一项加回。
4. **光线与构图自相矛盾**：`soft hard light`、`backlit and front-lit`、`tight negative space`、`wide shot close-up`。一个镜头只留一个主光方向、一个景别、一个主要构图意图。
5. **忽略模型偏置与画幅**：模型默认居中、正面、亮、饱和、浅景深；9:16 会裁掉环境，16:9 更适合关系。要偏就明说；要连续就先定画幅与色板，再写每个镜头。

## 进阶：镜头序列、色彩脚本与一致性

- **景别递进**：建立（大远景）→ 关系（中景/过肩）→ 情绪（特写/大特写）。一组镜头至少有一次景别跳变，否则节奏平。
- **光向连续**：同一场戏里主光方向与色温关系要稳定，否则观众潜意识会觉得“不是同一时刻”。把光线描述存成模板字段，比每镜重写更稳。
- **色彩脚本（color script）**：为整条 30–60 秒短片提前安排每种情绪的主色与色温，例如孤独=青蓝+琥珀点缀、回忆=低饱和暖黄、转折=高对比红。色彩变化服务叙事，而不是每张图单独好看。
- **视线与轴线**：先定角色的视线方向，后续镜头保持一致；Ch 15 的 180° 规则就建立在这个一致性上。分镜表里要标视线。
- **可复用的镜头包（shot package）**：把常用镜头/光/色组合存成预设，如“夜戏纪实包”：`35mm film grain, muted teal and amber palette, practical lights, shallow depth of field, natural skin texture`。预设保证系列一致，再用变量覆盖个别镜头。
- **为竖屏与字幕留负空间**：9:16 短视频常在画面上方或下方叠字，镜头设计时就留出负空间或低细节区，比后期硬压字干净（Ch 21 讲封面与画幅）。
- **AI 偏置对抗清单**：主体居中→写清三分位置；正面平光→写侧光或逆光；过饱和→写 muted/desaturated 加具体色板；过度磨皮→写 natural skin texture, pores；背景太干净→写 lived-in, cluttered, realistic detail；对称呆板→写 off-center, asymmetrical composition。
- **模板字段化**：把 Ch 02 的六槽位扩展成工作表的视觉字段，同一套字段同时用于分镜表与迭代日志；换模型时只改参数与语法，不改视觉设计。

## 动手练习

任务：为一场 15 秒的无对白小戏设计 3 个镜头，交付一份镜头设计工作表、3 张生成图（或 3 段提示词加参考图说明）和一段连续性自检。

1. 写一句场景意图：谁、在哪、发生什么、情绪走向。
2. 为 3 个镜头各填一张工作表（可裁剪字段，但景别、角度、光、色、构图不能省）。
3. 让三个镜头的景别形成递进，保持同一光向、同一色板、同一质感；至少给两个镜头写清主体在三分线的哪一侧与视线方向。
4. 生成图片，每张至少 4 个 seed，对照验收清单挑一张；记录失败最多的一项。
5. 只改一个镜头的光位或景别，比较前后效果，写一句结论。

验收标准：三镜头能连成同一场戏；工作表字段完整，提示词里没有互相冲突的视觉词；能指出每张图最明显的 AI 偏置及你的应对。

加分：把同一场戏改成竖屏 9:16，重新安排负空间与景别，并说明哪些镜头需要重新设计，而不是一裁了之。

---

## 本章重点整理

- 视觉语言是把“感觉”翻译成可执行约束的词汇表：景别、机位、焦距/景深、构图、光位/光质/影调、色彩、质感。
- 景别决定信息量与情绪距离；机位与角度决定权力关系；焦距与景深决定空间感与背景信息量。
- 光线优先拆方向、性质、影调三组；一个镜头选一个主光方向、一个光质、一个影调。
- 色彩要绑定到具体元素，区分主色、辅色、点缀色与色温；系列镜头需要色彩脚本与光向连续性。
- 模型学的是图文对里的统计关联，不是光学物理；精确构图、身份与风格要靠参考图与条件控制补足。
- 镜头设计工作表让“意图 → 变量 → 提示词 → 验收”可检查、可交接。

## 自我检核

- [ ] 不看笔记，能画出表里的七种景别，并各说一个适用场景。
- [ ] 能解释为什么 85mm 人像会显得背景更近，以及为什么模型只是“倾向”而不是真的换了镜头。
- [ ] 能说出三分法、引导线、负空间、对称各自把观众视线引到哪里。
- [ ] 能说出主光、辅光、轮廓光的作用，并区分硬光与软光、高调与低调。
- [ ] 能解释为什么“冷色调”不是一个可执行的色彩指令，并示范如何把颜色绑定到具体元素。
- [ ] 能针对“电影感”这类抽象提示词写出至少 6 个具体视觉变量，并指出其中一个可能冲突的组合。
- [ ] 能用镜头设计工作表检查一张生成图是否符合分镜意图。

## 延伸阅读

### 景别、角度与构图

- **[Guide to Camera Shots: Every Shot Size Explained](https://www.studiobinder.com/blog/types-of-camera-shots-sizes-in-film/)** — StudioBinder
  - **读哪里、为什么读**：从 establishing shot 到 extreme close-up 的逐级说明与示例，建立景别与叙事用途的对应关系；配合本章景别表读。
- **[Camera Angles Explained: The Different Types of Camera Shots in Film](https://www.studiobinder.com/blog/types-of-camera-shot-angles-in-film/)** — StudioBinder
  - **读哪里、为什么读**：eye level、low angle、high angle、Dutch angle 等角度及示例，补充本章机位与情绪关系的图例。
- **《The Visual Story》— Bruce Block（Focal Press，2001 初版，后续多版）**
  - **读哪里、为什么读**：空间、线条、形状、影调与色彩如何构成视觉结构的章节；把景别、构图、光线、色彩放进同一个框架，适合在分镜与连续性上继续深入。

### 镜头、景深与光线

- **[Understanding Depth of Field in Photography](https://www.cambridgeincolour.com/tutorials/depth-of-field.htm)** — Cambridge in Colour
  - **读哪里、为什么读**：开头的景深直觉、CONTROLLING DEPTH OF FIELD 与 FOCAL LENGTH AND DEPTH OF FIELD 两节（公式推导可跳过）；讲清光圈、焦距、距离、传感器尺寸与景深的关系，帮你理解为何镜头词只是模型线索。
- **[Three-Point Video Lighting: Key, Fill, & Backlight Setup Guide](https://www.studiobinder.com/blog/three-point-lighting-setup/)** — StudioBinder
  - **读哪里、为什么读**：Key Light、Fill Light、Backlight 三节；配合本章灯光示意图，掌握主光/辅光/轮廓光的标准分工与摆位。

现在你有了提示词骨架和视觉词汇，但模型内部到底如何把文字变成图像、参数为什么会互相牵扯？下一章打开扩散模型的黑箱。

→ [Ch 04 图片生成机制：扩散、潜空间与关键参数](./04-image-generation-mechanics.md)
