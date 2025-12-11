import fitz

# 打开 PDF
pdf0 = fitz.open("./figs/0_lu2025_fewshot_all_model_curves.pdf")  # 最上面
pdf1 = fitz.open("./figs/8_lu2025_all_model_fewshot.pdf")  # 最下面

page0 = pdf0[0]
page1 = pdf1[0]

# 参数
scale0 = 1  # pdf0 宽度缩放
gap = 1      # 图之间间距

w0, h0 = page0.rect.width * scale0, page0.rect.height * scale0
w1, h1 = page1.rect.width, page1.rect.height

# 总页面尺寸
new_width = max(w0, w1)
new_height = h0 + h1 + 2 * gap  # 顶部 + 中间 + 底部 + 间距

# 创建一个新的空白 PDF
merged = fitz.open()
new_page = merged.new_page(width=new_width, height=new_height)

# ---- pdf0（顶部，居中）----
x0 = (new_width - w0) / 2
y0 = 0
new_page.show_pdf_page(
    fitz.Rect(x0, y0, x0 + w0, y0 + h0),
    pdf0, 0
)

# ---- pdf1（底部）----
y1 = h0 + 2 * gap
new_page.show_pdf_page(
    fitz.Rect(0, y1, w1, y1 + h1),
    pdf1, 0
)

# 保存合并后的 PDF
merged.save("./figs/combine_Lu2025_fewshot.pdf")
merged.close()
pdf0.close()
pdf1.close()
