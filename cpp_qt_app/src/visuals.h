#pragma once
#include <QImageReader>
#include <QJsonArray>
#include <QJsonObject>
#include <QPainter>
#include <QPainterPath>
#include <QWidget>

inline const QColor cyan("#4ce2cb"), blue("#81a9ff"), muted("#9cb3c7");
inline const char *theme = R"(
QMainWindow,#shell {background:#0b1420;}
QMenuBar,QMenu,QToolBar,QStatusBar {background:#101e2c;color:#e7eef5;}
QMenuBar::item {padding:5px 11px;}
QMenuBar::item:selected,QMenu::item:selected,QToolButton:hover {background:#28505a;}
QMenu::item {padding:7px 24px;}
QToolBar {border:0;border-bottom:1px solid #293e52;padding:3px 8px;spacing:7px;}
QToolButton {padding:4px 8px;border-radius:4px;}
QStatusBar {border-top:1px solid #293e52;}
QStatusBar::item {border:0;}
QListWidget {background:#101e2c;color:#c5d6e2;border:1px solid #31485e;border-radius:5px;selection-background-color:#28505a;}
QListWidget::item {padding:4px 6px;}
QWidget {color:#e7eef5;font:13px "Microsoft YaHei UI";}
#sidebar {background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #162f46,stop:1 #0d1a2b);border-right:1px solid #25394a;}
QFrame#panel {background:#101e2c;border:1px solid #293e52;border-radius:12px;}
#brand {font-size:23px;font-weight:700;}
#heading {font-size:29px;font-weight:700;}
#homeEyebrow {color:#61e4d3;font-size:13px;font-weight:700;}
#homeTitle {color:#f1f8fb;font-size:43px;font-weight:700;}
#homeIntro {color:#becfde;font-size:15px;}
#homeCaption {background:#142936;color:#b5c9d7;border:1px solid #486473;border-radius:6px;padding:4px 8px;font-size:11px;}
#homeSection {color:#edf6fb;font-size:17px;font-weight:700;}
QPushButton#homePrimary {padding:11px 17px;font-size:14px;}
#section {font-size:15px;font-weight:700;}
#muted {color:#a0b5c7;}
#result {font-size:28px;font-weight:700;color:#4ce2cb;}
QPushButton {padding:7px 12px;min-height:18px;background:#1a2b3b;border:1px solid #30485e;border-radius:7px;}
QPushButton:hover {background:#263d51;border-color:#537189;}
QPushButton:focus {border-color:#4ce2cb;}
QPushButton:disabled {background:#13212f;color:#708496;border-color:#233749;}
QPushButton[primary="true"] {background:#4ce2cb;color:#09232a;border-color:#4ce2cb;font-weight:700;}
QPushButton[primary="true"]:hover {background:#8df0e1;}
QPushButton[primary="true"]:disabled {background:#24433f;color:#9bbcb9;border-color:#35524e;}
QPushButton[nav="true"] {text-align:left;min-height:22px;padding:7px 13px;background:transparent;color:#b0c3d4;border-color:transparent;}
QPushButton[nav="true"]:hover {background:#1b3041;}
QPushButton[nav="true"]:checked {background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #125461,stop:1 #223d62);color:#92ffe8;border-color:#28605f;font-weight:700;}
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox {background:#0c1723;border:1px solid #2a4055;border-radius:6px;padding:6px 8px;min-height:17px;}
QLineEdit:focus,QComboBox:focus,QSpinBox:focus,QDoubleSpinBox:focus {border-color:#4ce2cb;}
QLineEdit:disabled,QComboBox:disabled,QSpinBox:disabled,QDoubleSpinBox:disabled {color:#8da0b1;}
QComboBox QAbstractItemView {background:#152839;color:#e7eef5;selection-background-color:#28505a;}
QHeaderView::section {color:#b5c7d7;background:#192c3d;border:none;padding:6px;}
QTableWidget,QPlainTextEdit {background:#0c1723;border:1px solid #263b50;border-radius:7px;selection-background-color:#224d59;}
QPlainTextEdit {color:#a9c1d4;font:12px "Microsoft YaHei UI";padding:5px;}
QProgressBar {border:0;background:#233749;border-radius:3px;}
QProgressBar::chunk {background:#4ce2cb;border-radius:3px;}
QToolTip {color:#e7eef5;background:#183044;border:1px solid #3b637a;}
)";

class Plot : public QWidget {
public:
    Plot() { setMinimumHeight(145); }
    void reset(int epochs) {
        epochs_ = epochs;
        points_.clear();
        update();
    }
    void showCurve(int k){curve=k;update();}
    void append(int epoch, double map50, double map95,double precision,double recall,double loss) {
        points_.append({epoch, map50, map95,precision,recall,loss});
        update();
    }
protected:
    void paintEvent(QPaintEvent *) override {
        QPainter paint(this);
        paint.setRenderHint(QPainter::Antialiasing);
        const QRectF area = rect().adjusted(37, 13, -16, -26);
        paint.setPen(Qt::NoPen);
        paint.setBrush(QColor("#0c1723"));
        paint.drawRoundedRect(rect().adjusted(0, 0, -1, -1), 7, 7);
        double top=1.;if(curve==2)for(auto p:points_)top=qMax(top,p.loss);
        for (int tick = 0; tick <= 4; ++tick) {
            const qreal y = area.bottom() - area.height() * tick / 4;
            paint.setPen(QColor("#263a4e"));
            paint.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
            paint.setPen(muted);
            paint.drawText(QRectF(1, y - 8, 29, 16), Qt::AlignRight | Qt::AlignVCenter,
                           QString::number(top*tick / 4.0, 'f', 2));
        }
        const QRectF axis(area.left(), area.bottom() + 6, area.width(), 17);
        paint.setPen(muted);
        paint.drawText(axis, Qt::AlignCenter, QStringLiteral("训练轮次"));
        paint.drawText(axis, Qt::AlignLeft, "1");
        if (epochs_ > 1) paint.drawText(axis, Qt::AlignRight, QString::number(epochs_));
        if (points_.isEmpty()) {
            paint.drawText(area, Qt::AlignCenter, QStringLiteral("完成第一轮训练后显示曲线"));
            return;
        }
        for (int metric = 0; metric < (curve==2?1:2); ++metric) {
            const QColor color = metric == 0 ? cyan : blue;
            QPainterPath line;
            for (const auto &point : points_) {
                const QPointF pos(epochs_ == 1 ? area.center().x()
                    : area.left() + area.width() * (point.epoch - 1) / (epochs_ - 1),
                    area.bottom() - area.height() * (curve==2 ? point.loss/top : curve==1 ? (metric?point.recall:point.precision) : (metric?point.map95:point.map50)));
                if (line.elementCount() == 0) line.moveTo(pos);
                else line.lineTo(pos);
            }
            paint.setPen(QPen(color, 2.2));
            paint.drawPath(line);
            paint.setPen(Qt::NoPen);
            paint.setBrush(color);
            paint.drawEllipse(line.currentPosition(), 3.7, 3.7);
        }
    }
private:
    struct Point { int epoch; double map50; double map95,precision,recall,loss; };
    int curve=0;
    QList<Point> points_;
    int epochs_ = 30;
};

class Preview : public QWidget {
public:
    Preview() { setMinimumHeight(200); }
    void showImage(const QString &path) {
        boxes_ = {};
        QImageReader reader(path);
        reader.setAutoTransform(true);
        image_ = path.isEmpty() ? QPixmap{} : QPixmap::fromImage(reader.read());
        update();
    }
    void setBoxes(const QJsonArray &boxes) {
        boxes_ = boxes;
        update();
    }
protected:
    void paintEvent(QPaintEvent *) override {
        QPainter paint(this);
        paint.setRenderHint(QPainter::Antialiasing);
        paint.setRenderHint(QPainter::SmoothPixmapTransform);
        paint.setPen(Qt::NoPen);
        paint.setBrush(QColor("#09131e"));
        paint.drawRoundedRect(rect().adjusted(0, 0, -1, -1), 8, 8);
        const auto area = rect().adjusted(8, 8, -8, -8);
        if (image_.isNull()) {
            paint.setPen(muted);
            paint.drawText(area, Qt::AlignCenter, QStringLiteral("检测结果将在这里显示"));
            return;
        }
        const auto size = image_.size().scaled(area.size(), Qt::KeepAspectRatio);
        const QPoint offset((area.width() - size.width()) / 2, (area.height() - size.height()) / 2);
        const QRect target(area.topLeft() + offset, size);
        paint.drawPixmap(target, image_);
        paint.setClipRect(target);
        const qreal sx = qreal(size.width()) / image_.width();
        const qreal sy = qreal(size.height()) / image_.height();
        QFont tag = font();
        tag.setBold(true);
        tag.setPixelSize(13);
        paint.setFont(tag);
        QRegion labels;
        for (const auto &entry : boxes_) {
            const auto box = entry.toObject();
            const auto xy = box.value("xyxy").toArray();
            if (xy.size() != 4) continue;
            const QRectF rect(target.left() + sx * xy.at(0).toDouble(),
                              target.top() + sy * xy.at(1).toDouble(),
                              sx * (xy.at(2).toDouble() - xy.at(0).toDouble()),
                              sy * (xy.at(3).toDouble() - xy.at(1).toDouble()));
            const auto score = QString::number(box.value("confidence").toDouble(), 'f', 3);
            const auto cls = box.value("class_name").toString();
            const auto name = boxes_.size() > 1 && cls == "climbing" ? score : cls + "  " + score;
            const QColor ink("#1052bb");
            paint.setBrush(Qt::NoBrush);
            paint.setPen(QPen(ink, 2.5));
            paint.drawRect(rect);
            const int w = qMin(target.width(), paint.fontMetrics().horizontalAdvance(name) + 14);
            const int h = paint.fontMetrics().height() + 5;
            QRect badge(qBound(target.left(), int(rect.left()), target.right() - w + 1),
                        qMax(target.top(), int(rect.top()) - h), w, h);
            if (labels.intersects(badge)) {
                for (int delta : {-1, 1, -2, 2, -3, 3}) {
                    const auto pos = badge.translated(0, delta * (h + 2));
                    if (target.contains(pos) && !labels.intersects(pos)) {
                        badge = pos;
                        break;
                    }
                }
            }
            labels += badge;
            paint.fillRect(badge, ink);
            paint.setPen(Qt::white);
            paint.drawText(badge, Qt::AlignCenter, name);
        }
    }
private:
    QPixmap image_;
    QJsonArray boxes_;
};
