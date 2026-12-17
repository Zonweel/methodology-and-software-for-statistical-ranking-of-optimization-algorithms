from patrakit import Report, Heading, Text, KPIRow, Table, Chart, Image

# Данные, которые обычно приходят из других модулей (API, БД)
sales_data = [
    {"region": "North", "revenue": 1250000, "growth": 0.12},
    {"region": "South", "revenue": 980000, "growth": 0.07},
    {"region": "East", "revenue": 1120000, "growth": 0.09},
    {"region": "West", "revenue": 850000, "growth": -0.03},
]

report = Report(
    title="Quarterly Sales Review",
    subtitle="Q4 2026",
    theme="modern",
    blocks=[
        Image(
            "logo.png",                     # путь к файлу
            alt_text="Company logo",        # альтернативный текст
            width=0.4,                      # ширина: доля от ширины контента (0–1)
        ),
        Heading("Summary"),
        Text("Revenue grew in three of four regions."),
        KPIRow({"Revenue": "$4.2M", "New accounts": 128}),
        Heading("Revenue by region", level=2),
        Chart.bar(
            sales_data,
            x="region",
            y="revenue",
            title="Revenue by region",
            alt_text="Bar chart comparing revenue in four regions",
        ),
        Table(
            sales_data,
            formats={"revenue": "currency:USD", "growth": "percent:1"},
        ),
    ],
)

result = report.save("review.pdf")
print(result.path)

for warning in result.warnings:
    print(f"{warning.code}: {warning.message}")
