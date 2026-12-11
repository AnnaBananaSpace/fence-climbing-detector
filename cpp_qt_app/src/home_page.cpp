#include "home_page.h"

#include <QFont>
#include <QHBoxLayout>
#include <QLabel>
#include <QLinearGradient>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QVBoxLayout>
#include <QWidget>

namespace {
class Hero : public QWidget {
public:
    Hero() { setMinimumHeight(285); }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter paint(this);
        paint.setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform);
        const QRectF bounds = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
        QPainterPath outline;
        outline.addRoundedRect(bounds, 17, 17);
        paint.save();
        paint.setClipPath(outline);
        paint.fillRect(bounds, QColor("#102a38"));
        if (!photo_.isNull()) {
            const QSizeF crop = photo_.size().scaled(size(), Qt::KeepAspectRatioByExpanding);
            const QPointF topLeft(bounds.right() - crop.width(), (bounds.height() - crop.height()) * 0.42);
            paint.drawPixmap(QRectF(topLeft, crop), photo_, QRectF(photo_.rect()));
        }
        QLinearGradient shade(bounds.topLeft(), bounds.topRight());
        shade.setColorAt(0.0, QColor(8, 18, 29, 252));
        shade.setColorAt(0.35, QColor(8, 18, 29, 240));
        shade.setColorAt(0.60, QColor(8, 18, 29, 148));
        shade.setColorAt(0.85, QColor(8, 18, 29, 28));
        shade.setColorAt(1.0, QColor(8, 18, 29, 24));
        paint.fillRect(bounds, shade);
        QLinearGradient vignette(0, bounds.center().y(), 0, bounds.bottom());
        vignette.setColorAt(0.0, QColor(8, 18, 29, 0));
        vignette.setColorAt(1.0, QColor(8, 18, 29, 154));
        paint.fillRect(bounds, vignette);
        paint.setPen(QColor(132, 207, 217, 23));
        for (int x = 0; x < 185; x += 27) paint.drawLine(x, 0, x, 80);
        for (int y = 0; y < 81; y += 27) paint.drawLine(0, y, 175, y);
        paint.restore();
        paint.setPen(QColor("#315361"));
        paint.drawPath(outline);
    }

private:
    QPixmap photo_{QStringLiteral(":/home/fence-scene.png")};
};

class ToolCard : public QPushButton {
public:
    ToolCard(ToolPage page, const QString &title, const QString &description, QColor accent)
        : QPushButton(title), page_(page), description_(description), accent_(accent) {
        setAccessibleDescription(description);
        setMinimumSize(185, 141);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
        setCursor(Qt::PointingHandCursor);
        setFocusPolicy(Qt::StrongFocus);
        setAttribute(Qt::WA_Hover);
    }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter paint(this);
        paint.setRenderHint(QPainter::Antialiasing);
        const auto bounds = QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5);
        const bool highlight = underMouse() || hasFocus();
        paint.setPen(highlight ? accent_ : QColor("#294153"));
        paint.setBrush(isDown() ? QColor("#193444")
                      : highlight ? QColor("#172c3c") : QColor("#112230"));
        paint.drawRoundedRect(bounds, 13, 13);

        paint.setPen(Qt::NoPen);
        QColor tint = accent_;
        tint.setAlpha(33);
        paint.setBrush(tint);
        paint.drawRoundedRect(QRectF(16, 15, 37, 37), 9, 9);
        paint.save();
        paint.translate(24, 23);
        paint.setBrush(Qt::NoBrush);
        paint.setPen(QPen(accent_, 1.75, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        drawIcon(paint);
        paint.restore();

        paint.setPen(QPen(highlight ? accent_ : QColor("#99b1c2"), 1.6, Qt::SolidLine, Qt::RoundCap));
        const qreal x = bounds.right() - 22;
        paint.drawLine(QPointF(x - 10, 33), QPointF(x, 33));
        paint.drawLine(QPointF(x - 5, 28), QPointF(x, 33));
        paint.drawLine(QPointF(x - 5, 38), QPointF(x, 33));

        QFont titleFont = font();
        titleFont.setPixelSize(17);
        titleFont.setWeight(QFont::DemiBold);
        paint.setFont(titleFont);
        paint.setPen(QColor("#edf6fb"));
        paint.drawText(QRectF(16, 61, bounds.width() - 32, 25), Qt::AlignVCenter, text());
        QFont bodyFont = font();
        bodyFont.setPixelSize(13);
        paint.setFont(bodyFont);
        paint.setPen(QColor("#a2b9c9"));
        paint.drawText(QRectF(16, 94, bounds.width() - 32, bounds.height() - 105),
                       Qt::AlignTop | Qt::TextWordWrap, description_);
    }

private:
    void drawIcon(QPainter &paint) const {
        switch (page_) {
        case ToolPage::Train: {
            paint.drawPolyline(QPolygonF{QPointF(1, 2), QPointF(1, 20), QPointF(21, 20)});
            paint.drawPolyline(QPolygonF{QPointF(5, 15), QPointF(10, 9), QPointF(14, 12), QPointF(21, 4)});
            break;
        }
        case ToolPage::Quantize: {
            paint.drawPolyline(QPolygonF{QPointF(2, 7), QPointF(11, 2), QPointF(20, 7),
                QPointF(11, 12), QPointF(2, 7)});
            paint.drawPolyline(QPolygonF{QPointF(2, 12), QPointF(11, 17), QPointF(20, 12)});
            paint.drawPolyline(QPolygonF{QPointF(2, 17), QPointF(11, 22), QPointF(20, 17)});
            break;
        }
        case ToolPage::Detect:
            for (const QPoint offset : {QPoint(0, 0), QPoint(21, 0), QPoint(0, 21), QPoint(21, 21)}) {
                const int dx = offset.x() ? -6 : 6;
                const int dy = offset.y() ? -6 : 6;
                paint.drawLine(offset, offset + QPoint(dx, 0));
                paint.drawLine(offset, offset + QPoint(0, dy));
            }
            paint.drawEllipse(QPointF(10.5, 10.5), 2.5, 2.5);
            break;
        case ToolPage::Home:
            break;
        }
    }

    ToolPage page_;
    QString description_;
    QColor accent_;
};
}

QWidget *makeHomePage(const std::function<void(ToolPage)> &openPage,
                      const std::function<void()> &openSingleImage) {
    auto *page = new QWidget;
    auto *layout = new QVBoxLayout(page);
    layout->setContentsMargins(23, 22, 23, 22);
    layout->setSpacing(14);

    auto *hero = new Hero;
    auto *heroLayout = new QHBoxLayout(hero);
    heroLayout->setContentsMargins(29, 22, 20, 18);
    heroLayout->setSpacing(0);
    auto *copy = new QWidget;
    copy->setMaximumWidth(455);
    auto *copyLayout = new QVBoxLayout(copy);
    copyLayout->setContentsMargins(0, 0, 0, 0);
    copyLayout->setSpacing(11);
    copyLayout->addStretch();
    auto *eyebrow = new QLabel(QStringLiteral("YOLO 目标检测"));
    eyebrow->setObjectName("homeEyebrow");
    copyLayout->addWidget(eyebrow);
    auto *title = new QLabel(QStringLiteral("翻越围栏检测"));
    title->setObjectName("homeTitle");
    copyLayout->addWidget(title);
    auto *intro = new QLabel(QStringLiteral("训练围栏翻越识别模型，查看检测框和置信度。"));
    intro->setObjectName("homeIntro");
    intro->setWordWrap(true);
    copyLayout->addWidget(intro);
    copyLayout->addSpacing(9);
    auto *single = new QPushButton(QStringLiteral("打开单图检测"));
    single->setObjectName("homePrimary");
    single->setProperty("primary", true);
    single->setCursor(Qt::PointingHandCursor);
    copyLayout->addWidget(single, 0, Qt::AlignLeft);
    copyLayout->addStretch();
    heroLayout->addWidget(copy, 4);
    heroLayout->addStretch(2);
    auto *caption = new QLabel(QStringLiteral("场景示意"));
    caption->setObjectName("homeCaption");
    heroLayout->addWidget(caption, 0, Qt::AlignBottom);
    QObject::connect(single, &QPushButton::clicked, page, openSingleImage);
    layout->addWidget(hero, 3);

    auto *heading = new QLabel(QStringLiteral("功能入口"));
    heading->setObjectName("homeSection");
    layout->addWidget(heading);
    auto *cards = new QHBoxLayout;
    cards->setSpacing(12);
    auto addCard = [&](ToolPage tool, const QString &name, const QString &description, const QColor &accent) {
        auto *card = new ToolCard(tool, name, description, accent);
        cards->addWidget(card, 1);
        QObject::connect(card, &QPushButton::clicked, page, [openPage, tool] { openPage(tool); });
    };
    addCard(ToolPage::Train, QStringLiteral("模型训练"),
            QStringLiteral("选择 YOLO 数据集，查看每轮验证曲线。"), QColor("#54e3cd"));
    addCard(ToolPage::Quantize, QStringLiteral("模型量化"),
            QStringLiteral("导出配套的 FP32 和 INT8 ONNX 模型。"), QColor("#8cb6ff"));
    addCard(ToolPage::Detect, QStringLiteral("检测与评估"),
            QStringLiteral("查看画框结果，对比模型精度与耗时。"), QColor("#c6b4ff"));
    layout->addLayout(cards, 1);
    return page;
}
