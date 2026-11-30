# IMOK94 的工程手记

[访问博客](https://imok94.github.io/) · [文章目录](https://imok94.github.io/posts/) · [阅读路线](https://imok94.github.io/series/)

这个中文技术博客使用 Hugo 0.138.0 构建，由 GitHub Pages 托管。文章正文保存在 `content/posts/`。

## 写文章

在项目根目录运行以下命令创建草稿并启动本地预览。

```sh
hugo new content posts/my-note.md
hugo server -D
```

在新文件中填写 `title`、`description`、`params.topic` 和正文。准备发布时，把 `draft` 改为 `false`。文章目录会根据主题自动生成筛选项。同一条阅读路线内的文章可通过 `params.readingOrder` 指定先后顺序。路线定义在 `layouts/partials/routes.html`。

## 发布

将文章提交到 `main` 后，GitHub Actions 会运行 **Deploy Hugo site to Pages**。在 Actions 中打开对应提交，依次查看 `build` 和 `deploy`。构建产物来自该次运行的临时目录。
