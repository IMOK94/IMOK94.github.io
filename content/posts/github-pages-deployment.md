+++
title = '从 git push 到 GitHub Pages'
date = '2026-11-30T09:10:00+08:00'
description = '跟着仓库里的工作流，从一次推送追到生成的 HTML，再定位线上文章没有更新的原因。'
draft = false

[params]
  topic = '博客搭建'
  readingOrder = 2
+++

推送一篇 Markdown 文章之后，GitHub 仓库会先出现新的提交，博客随后才会更新。这中间有两个可以独立检查的结果。第一个是 Hugo 生成的网站文件，第二个是 GitHub Pages 对这批文件的部署记录。沿着同一个提交检查这两处，就能找出更新停在哪里。

## 推送前记下文章的地址

以 `content/posts/cache-notes.md` 为例，先在有 `hugo.toml` 的目录运行 `hugo server`，打开终端显示的本机地址，确认 `/posts/cache-notes/` 可以访问。接着用 `git status --short` 检查待提交的改动。下面以当前分支为 `main`、文章已经写完为例。

```sh
git add content/posts/cache-notes.md
git diff --cached
git commit -m "添加浏览器缓存笔记"
git push origin main
git rev-parse --short HEAD
```

最后一条命令会打印本次提交的短编号。在 GitHub 的 **Actions** 页打开 **Deploy Hugo site to Pages**，用这个编号找到对应的运行记录。如果通过 Pull Request 合并到 `main`，则用合并后 `main` 上的提交编号定位。

## 一次发布经过哪两步

**第一步由 `build` 生成网页。** 本仓库的 `.github/workflows/hugo.yml` 会在推送到 `main` 时启动，也提供手动运行入口。构建任务检出源码，向 Pages 读取站点地址，把这个地址传给 Hugo 的 `--baseURL`。Hugo 生成 HTML、样式等静态文件，工作流再把 `public/` 目录上传为本次运行的部署产物。示例文章对应的文件是 `public/posts/cache-notes/index.html`。

**第二步由 `deploy` 发布产物。** 工作流用 `needs: build` 指定依赖关系，构建成功后才会进入部署任务。`actions/deploy-pages` 把本次产物部署到 `github-pages` 环境。部署完成后，从该环境的链接进入站点，再打开文章地址。这样可以同时核对域名、首页和文章页。

## 对着运行记录定位问题

| 看到的现象 | 先查哪里 | 看什么证据 |
| --- | --- | --- |
| 新提交有了，Actions 中没有这次运行 | 推送的分支、工作流的 `on.push.branches` | 本仓库监听 `main`。直接推送到其他分支时，要等改动进入 `main` 才会触发这条发布流程。 |
| `build` 失败，`deploy` 被跳过 | 展开 `build` 中第一个失败的步骤 | 如果失败在 Hugo 构建，按日志中的文件名和行号查 Markdown 的 front matter 或模板，再用本地 `hugo` 重现。 |
| 构建成功，部署任务报权限或环境错误 | 仓库 **Settings → Pages** 以及 `deploy` 日志 | 核对发布来源是否选了 **GitHub Actions**。工作流需要 `pages: write`、`id-token: write`，部署还要满足环境保护规则。 |
| 部署成功，首页可打开，单篇文章返回 404 | 该次运行的提交编号与构建产物 | 下载这次的 Pages 产物，解包后找 `posts/cache-notes/index.html`。文件缺失就查源文件路径、草稿状态和发布日期。文件存在就逐字核对线上路径。 |

如果文章出现了，但样式或图片加载失败，在浏览器的网络面板里找一个返回 404 的资源，查看浏览器实际请求的完整地址。对照部署环境给出的站点根地址，就能发现链接是否丢掉了项目子路径，或者仍指向旧域名。

这套发布顺序可以直接对照仓库配置。GitHub 文档说明了 Pages 产物、部署权限和任务依赖，Hugo 文档给出了完整的托管示例。[本仓库的发布工作流](https://github.com/IMOK94/IMOK94.github.io/blob/main/.github/workflows/hugo.yml) · [GitHub Pages 自定义工作流](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages) · [Hugo 部署到 GitHub Pages](https://gohugo.io/host-and-deploy/deploy-to-github-pages/)
