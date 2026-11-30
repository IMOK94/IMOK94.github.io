+++
title = '用 Hugo 写第一篇文章'
date = '2026-11-30T09:00:00+08:00'
description = '从一个 Markdown 文件开始，用两次本地预览确认文章何时会出现在站点上。'
draft = false

[params]
  topic = '博客搭建'
  readingOrder = 1
+++

假设要写一篇缓存笔记，希望先在本地看排版，等例子核对完再公开。Hugo 把这两步放在同一个 Markdown 文件里。文件开头的 *front matter* 保存标题、日期和草稿状态，分隔线之后才是读者看到的正文。

## 创建文章文件

在有 `hugo.toml` 的项目根目录执行这条命令。它会使用仓库里的 `archetypes/default.md` 模板，创建 `content/posts/cache-notes.md`，自动填入日期，并设为草稿。

```sh
hugo new content posts/cache-notes.md
```

打开新文件，保留生成的日期，把标题和正文换成自己的。这里是一份完整样例，日期仅用来演示带时区的写法。

```markdown
+++
title = '浏览器怎样知道缓存过期了'
date = '2024-12-12T10:00:00+08:00'
draft = true
description = '从第二次请求的响应头看缓存是否仍然有效。'
+++

## 第二次刷新时看什么

打开浏览器的网络面板，找到文档请求，记录响应里的 Cache-Control。
再刷新一次，比较状态码和传输大小。
```

上下两行 `+++` 把 TOML 字段与 Markdown 正文隔开。`title` 决定页面标题，`description` 给列表或页面模板提供摘要。默认 URL 取自文章路径，所以示例的地址是 `/posts/cache-notes/`。调整标题后，已有文章链接仍然可用。

## 用两次预览检查草稿

先运行 `hugo server -D`。浏览器打开终端打印的本机地址，再访问 `/posts/cache-notes/`，应当能看到正文。`-D` 允许本次预览包含草稿，文件里仍然保留 `draft = true`。

按 `Ctrl+C` 停止预览，去掉 `-D`，运行 `hugo server`。同一篇草稿现在应当从列表中消失，直接访问文章也会得到 404。接下来把 `draft` 改成 `false` 并保存，等待终端显示重新构建，再刷新页面。这个对照能帮你确认普通构建将采用哪种状态。

## 文件存在，为什么页面还没出现

| 现象 | 检查位置 | 处理方法 |
| --- | --- | --- |
| 启动时出现 TOML 解析错误 | 终端给出的文件名与行号 | 检查成对的引号、等号和两行 `+++`。特别注意从排版软件复制来的弯引号。 |
| 普通预览找不到，带 `-D` 可以看到 | 文件开头的 `draft` | 准备公开时写成布尔值 `false`，保存后再看普通预览。 |
| 已经去掉草稿标记，页面仍然是 404 | `publishDate` 以及未设置它时使用的 `date` | 把时间和时区与当前时间比较。未来发布的文章可以用 `hugo server -F` 提前查看。 |
| 本机可以直接打开，线上链接仍然是旧内容 | GitHub 对应提交的 Actions 运行记录 | 核对这个文件是否已推送到发布分支，再查看部署是否完成。 |

Hugo 在每次构建时判断日期。即使计划发布时间已到，线上静态页面也要等下一次构建和部署才会更新。

Hugo 官方文档给出了 front matter 字段和不同构建模式的完整定义。[Front matter](https://gohugo.io/content-management/front-matter/) · [草稿与发布规则](https://gohugo.io/getting-started/usage/#draft-future-and-expired-content)
