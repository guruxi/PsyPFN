import fitz

# 打开 PDF
pdf0 = fitz.open("./utility_curve/special_examples/subjects_29_6_gt.pdf")  # 最上面
pdf1 = fitz.open("./utility_curve/special_examples/subjects_29_0.3_6_0.4_2.pdf")  # 最下面
pdf2 = fitz.open("./utility_curve/special_examples/subjects_29_0.3_6_0.4_1.pdf")  # 中间

page0 = pdf0[0]
page1 = pdf1[0]
page2 = pdf2[0]

# 参数
scale0 = 1  # pdf0 宽度缩放
gap = 10      # 图之间间距

# 缩放尺寸
w0, h0 = page0.rect.width * scale0, page0.rect.height * scale0
w1, h1 = page1.rect.width, page1.rect.height
w2, h2 = page2.rect.width, page2.rect.height

# 总页面尺寸
new_width = max(w0, w1, w2)
new_height = h0 + h2 + h1 + 2 * gap  # 顶部 + 中间 + 底部 + 间距

merged = fitz.open()
new_page = merged.new_page(width=new_width, height=new_height)

# ---- pdf0（顶部，居中）----
x0 = (new_width - w0) / 2
y0 = 0
new_page.show_pdf_page(
    fitz.Rect(x0, y0, x0 + w0, y0 + h0),
    pdf0, 0
)

# ---- pdf2（中间）----
y2 = h0 + gap
new_page.show_pdf_page(
    fitz.Rect(0, y2, w2, y2 + h2),
    pdf2, 0
)

# ---- pdf1（底部）----
y1 = h0 + h2 + 2 * gap
new_page.show_pdf_page(
    fitz.Rect(0, y1, w1, y1 + h1),
    pdf1, 0
)

# 保存
merged.save("./figs/NCE_results_example.pdf")
merged.close()
pdf0.close()
pdf1.close()
pdf2.close()
