#include "annotation_page.h"

#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QGraphicsScene>
#include <QGraphicsView>
#include <QGraphicsPixmapItem>
#include <QGraphicsRectItem>
#include <QHBoxLayout>
#include <QImageReader>
#include <QKeySequence>
#include <QLabel>
#include <QListWidget>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QShortcut>
#include <QSignalBlocker>
#include <QSqlDatabase>
#include <QSqlQuery>
#include <QUuid>
#include <QVariant>
#include <QVBoxLayout>
#include <cmath>
#include <functional>

namespace {
const QStringList extensions{"*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"};
const QString fileFilter = QStringLiteral("图像 (*.jpg *.jpeg *.png *.bmp *.webp)");
constexpr double edgeTolerance = 0.000002;

bool atomicWrite(const QString &path, const QByteArray &data) {
    QSaveFile file(path);
    return file.open(QIODevice::WriteOnly) && file.write(data) == data.size() && file.commit();
}

QPushButton *button(QHBoxLayout *layout, const QString &title, const QString &name) {
    auto *widget = new QPushButton(title);
    widget->setObjectName(name);
    layout->addWidget(widget);
    return widget;
}
}

class AnnotationCanvas : public QGraphicsView {
public:
    explicit AnnotationCanvas(QWidget *parent) : QGraphicsView(parent) {
        setScene(new QGraphicsScene(this));
        setObjectName("annotationCanvas");
        setMinimumSize(450, 300);
        setBackgroundBrush(QColor("#111c28"));
        setRenderHint(QPainter::SmoothPixmapTransform);
        setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        setCursor(Qt::CrossCursor);
    }

    void load(const QImage &image, const QList<QRectF> &newBoxes) {
        scene()->clear();
        image_ = image;
        boxes = newBoxes;
        backups_.clear();
        marks_.clear();
        selected_ = -1;
        drag_ = nullptr;
        drawing_ = false;
        if (!image_.isNull()) scene()->addPixmap(QPixmap::fromImage(image_));
        scene()->setSceneRect(QRectF(QPointF(0, 0), image_.size()));
        redraw();
        fit();
    }

    bool canRemove() const { return selected_ >= 0; }
    bool canUndo() const { return !backups_.isEmpty(); }

    void remove() {
        if (!canRemove()) return;
        backups_.append(boxes);
        boxes.removeAt(selected_);
        selected_ = -1;
        redraw();
        changed(true);
    }

    void undo() {
        if (!canUndo()) return;
        boxes = backups_.takeLast();
        selected_ = -1;
        redraw();
        changed(true);
    }

    QList<QRectF> boxes;
    std::function<void(bool)> changed;

protected:
    void resizeEvent(QResizeEvent *event) override {
        QGraphicsView::resizeEvent(event);
        fit();
    }

    void mousePressEvent(QMouseEvent *event) override {
        if (event->button() != Qt::LeftButton || image_.isNull()) return;
        const auto point = mapToScene(event->position().toPoint());
        if (!sceneRect().contains(point)) return;
        anchor_ = point;
        drawing_ = true;
        drag_ = scene()->addRect(QRectF(anchor_, anchor_), outline("#57e0c0", 2));
        drag_->setZValue(3);
    }

    void mouseMoveEvent(QMouseEvent *event) override {
        if (drawing_) drag_->setRect(QRectF(anchor_, clamp(event->position().toPoint())).normalized());
    }

    void mouseReleaseEvent(QMouseEvent *event) override {
        if (!drawing_ || event->button() != Qt::LeftButton) return;
        drawing_ = false;
        delete drag_;
        drag_ = nullptr;
        const auto finish = clamp(event->position().toPoint());
        auto area = QRectF(anchor_, finish).normalized();
        const QRect viewRect = QRect(mapFromScene(anchor_), mapFromScene(finish)).normalized();
        if (viewRect.width() >= 5 && viewRect.height() >= 5) {
            backups_.append(boxes);
            boxes.append(area);
            selected_ = boxes.size() - 1;
            redraw();
            changed(true);
            return;
        }
        selected_ = -1;
        for (int i = boxes.size() - 1; i >= 0; --i) {
            if (boxes[i].contains(finish)) { selected_ = i; break; }
        }
        redraw();
        changed(false);
    }

private:
    static QPen outline(const char *color, int width) {
        QPen pen{QColor(color)};
        pen.setWidth(width);
        pen.setCosmetic(true);
        return pen;
    }

    QPointF clamp(QPoint view) const {
        const auto pixel = mapToScene(view);
        return {qBound(0.0, pixel.x(), double(image_.width())),
                qBound(0.0, pixel.y(), double(image_.height()))};
    }

    void redraw() {
        qDeleteAll(marks_);
        marks_.clear();
        for (int i = 0; i < boxes.size(); ++i) {
            auto *mark = scene()->addRect(boxes[i], i == selected_ ? outline("#ffca62", 3) : outline("#55e1bf", 2));
            mark->setZValue(1);
            marks_.append(mark);
        }
    }

    void fit() { if (!image_.isNull()) fitInView(sceneRect(), Qt::KeepAspectRatio); }

    QImage image_;
    QList<QList<QRectF>> backups_;
    QList<QGraphicsRectItem *> marks_;
    int selected_ = -1;
    bool drawing_ = false;
    QPointF anchor_;
    QGraphicsRectItem *drag_ = nullptr;
};

AnnotationPage::AnnotationPage(const QString &dataset, const QString &database, const QString &schema, QWidget *parent)
    : QWidget(parent), database_(database), schema_(schema), suggested_(dataset) {
    setObjectName("annotationPage");
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(22, 17, 22, 13);
    auto *title = new QLabel(QStringLiteral("图像标注"));
    title->setObjectName("heading");
    layout->addWidget(title);
    auto *hint = new QLabel(QStringLiteral("类别 0 · climbing     拖出目标框，单击已有框可选中。未发现翻越时可保存空标签。"));
    hint->setWordWrap(true);
    layout->addWidget(hint);
    auto *actions = new QHBoxLayout;
    auto *open = button(actions, QStringLiteral("打开数据集"), "openDataset");
    auto *import = button(actions, QStringLiteral("导入图片"), "importImages");
    actions->addStretch();
    previous_ = button(actions, QStringLiteral("上一张"), "previousImage");
    next_ = button(actions, QStringLiteral("下一张"), "nextImage");
    remove_ = button(actions, QStringLiteral("删除框"), "removeBox");
    undo_ = button(actions, QStringLiteral("撤销"), "undoBox");
    save_ = button(actions, QStringLiteral("保存标签"), "saveAnnotation");
    save_->setProperty("primary", true);
    layout->addLayout(actions);
    directory_ = new QLabel;
    directory_->setTextFormat(Qt::PlainText);
    directory_->setWordWrap(true);
    layout->addWidget(directory_);
    auto *body = new QHBoxLayout;
    list_ = new QListWidget;
    list_->setObjectName("annotationImages");
    list_->setMaximumWidth(165);
    list_->setTextElideMode(Qt::ElideMiddle);
    body->addWidget(list_);
    canvas_ = new AnnotationCanvas(this);
    body->addWidget(canvas_, 1);
    layout->addLayout(body, 1);
    imageInfo_ = new QLabel;
    imageInfo_->setTextFormat(Qt::PlainText);
    layout->addWidget(imageInfo_);
    feedback_ = new QLabel;
    feedback_->setTextFormat(Qt::PlainText);
    feedback_->setWordWrap(true);
    layout->addWidget(feedback_);

    connect(open, &QPushButton::clicked, this, &AnnotationPage::openDirectory);
    connect(import, &QPushButton::clicked, this, &AnnotationPage::importImages);
    connect(list_, &QListWidget::currentRowChanged, this, &AnnotationPage::selectImage);
    connect(previous_, &QPushButton::clicked, this, [this] { list_->setCurrentRow(row_ - 1); });
    connect(next_, &QPushButton::clicked, this, [this] { list_->setCurrentRow(row_ + 1); });
    connect(remove_, &QPushButton::clicked, canvas_, [this] { canvas_->remove(); });
    connect(undo_, &QPushButton::clicked, canvas_, [this] { canvas_->undo(); });
    connect(save_, &QPushButton::clicked, this, [this] { save(); });
    const QList<QPair<QKeySequence, QPushButton *>> shortcuts{
        {QKeySequence::Save, save_}, {QKeySequence::Undo, undo_}, {QKeySequence::Delete, remove_}};
    for (const auto &[key, action] : shortcuts) {
        auto *shortcut = new QShortcut(key, this);
        shortcut->setContext(Qt::WidgetWithChildrenShortcut);
        connect(shortcut, &QShortcut::activated, action, &QPushButton::click);
    }
    canvas_->changed = [this](bool changed) { dirty_ |= changed; updateState(); };
    if (QFileInfo(suggested_).isDir()) loadDirectory(suggested_);
    else updateState();
}

void AnnotationPage::message(const QString &text) {
    feedback_->setText(text);
    emit notice(text);
}

bool AnnotationPage::confirmLeave() {
    if (!dirty_) return true;
    const auto answer = QMessageBox::question(this, QStringLiteral("保存标注"),
        QStringLiteral("当前图片的标注有修改。是否先保存？"),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel, QMessageBox::Save);
    return answer == QMessageBox::Discard || (answer == QMessageBox::Save && save());
}

void AnnotationPage::openDirectory() {
    const auto path = QFileDialog::getExistingDirectory(this, QStringLiteral("选择 YOLO 数据集目录"),
                                                        root_.isEmpty() ? suggested_ : root_);
    if (!path.isEmpty() && confirmLeave()) loadDirectory(path);
}

void AnnotationPage::importImages() {
    const auto inputs = QFileDialog::getOpenFileNames(this, QStringLiteral("选择需要标注的原图"), {}, fileFilter);
    if (inputs.isEmpty()) return;
    const auto path = QFileDialog::getExistingDirectory(this, QStringLiteral("选择空目录或现有 climbing 数据集"),
                                                        root_.isEmpty() ? suggested_ : root_);
    if (path.isEmpty() || !confirmLeave()) return;
    const QDir root(path);
    const auto yamlPath = root.filePath("data.yaml");
    if (QFileInfo::exists(yamlPath)) {
        QFile yaml(yamlPath);
        const QRegularExpression supported(QStringLiteral("names\\s*:\\s*(?:\\[\\s*['\"]?climbing['\"]?\\s*\\]|(?:\\{\\s*|[\\r\\n]\\s*)0\\s*:\\s*['\"]?climbing['\"]?)"));
        if (!yaml.open(QIODevice::ReadOnly) || !supported.match(QString::fromUtf8(yaml.readAll())).hasMatch()) {
            message(QStringLiteral("请选择单类别 climbing 数据集，或选择空目录。"));
            return;
        }
    } else if (!root.entryList(QDir::NoDotAndDotDot | QDir::AllEntries).isEmpty()) {
        message(QStringLiteral("新数据集需要空目录。"));
        return;
    }
    if (!root.mkpath("train/images") || !root.mkpath("train/labels") ||
        (!QFileInfo::exists(yamlPath) && !atomicWrite(yamlPath, "train: train/images\nval: valid/images\nnc: 1\nnames: [climbing]\n"))) {
        message(QStringLiteral("无法创建数据集，请检查目录权限。"));
        return;
    }
    int copied = 0;
    for (const auto &input : inputs) {
        QImageReader image(input);
        if (!image.canRead()) continue;
        const QFileInfo source(input);
        auto name = source.fileName();
        QDir images(root.filePath("train/images"));
        QDir labels(root.filePath("train/labels"));
        if (!images.entryList({source.completeBaseName() + ".*"}, QDir::Files).isEmpty() ||
            labels.exists(source.completeBaseName() + ".txt"))
            name = source.completeBaseName() + "_" + QUuid::createUuid().toString(QUuid::Id128).left(8) + "." + source.suffix();
        if (QFile::copy(input, images.filePath(name))) ++copied;
    }
    loadDirectory(path);
    message(QStringLiteral("已导入 %1 / %2 张。请为每张图片保存标签后再训练。").arg(copied).arg(inputs.size()));
}

void AnnotationPage::loadDirectory(const QString &path) {
    root_ = QFileInfo(path).canonicalFilePath();
    files_.clear();
    row_ = -1;
    dirty_ = false;
    valid_ = false;
    const QDir base(root_);
    for (const auto &folder : {"images", "train/images", "valid/images", "val/images", "test/images"}) {
        const QDir images(base.filePath(folder));
        for (const auto &file : images.entryList(extensions, QDir::Files | QDir::Readable, QDir::Name))
            files_.append(QString::fromLatin1(folder) + "/" + file);
    }
    {
        const QSignalBlocker block(list_);
        list_->clear();
        for (const auto &file : files_) {
            auto *item = new QListWidgetItem(QFileInfo(file).fileName(), list_);
            item->setToolTip(file);
        }
    }
    canvas_->load({}, {});
    directory_->setText(root_);
    feedback_->clear();
    if (files_.isEmpty()) message(QStringLiteral("目录没有可标注图片。请选择含 images 或 train/images 的目录。"));
    else list_->setCurrentRow(0);
    updateState();
}

QString AnnotationPage::labelPath() const {
    auto path = files_.at(row_);
    const auto slash = path.lastIndexOf('/');
    path = path.left(slash).chopped(6) + "labels/" + QFileInfo(path).completeBaseName() + ".txt";
    return QDir(root_).filePath(path);
}

void AnnotationPage::selectImage(int index) {
    if (index < 0 || index >= files_.size() || index == row_) return;
    if (!confirmLeave()) {
        const QSignalBlocker block(list_);
        list_->setCurrentRow(row_);
        return;
    }
    dirty_ = false;
    row_ = index;
    feedback_->clear();
    QImage image(QDir(root_).filePath(files_[index]));
    valid_ = !image.isNull();
    QList<QRectF> boxes;
    if (valid_) {
        QFile labels(labelPath());
        if (labels.exists() && !labels.open(QIODevice::ReadOnly)) valid_ = false;
        if (labels.isOpen()) {
            const QRegularExpression spaces(QStringLiteral("\\s+"));
            while (!labels.atEnd()) {
                const auto line = QString::fromUtf8(labels.readLine()).trimmed();
                if (line.isEmpty()) continue;
                const auto fields = line.split(spaces);
                if (fields.size() != 5 || fields[0] != "0") { valid_ = false; break; }
                double values[4];
                for (int i = 0; i < 4; ++i) {
                    bool ok;
                    values[i] = fields[i + 1].toDouble(&ok);
                    if (!ok || !std::isfinite(values[i])) valid_ = false;
                }
                const QRectF rect(values[0] - values[2] / 2, values[1] - values[3] / 2, values[2], values[3]);
                const QRectF normalized(0, 0, 1, 1);
                if (!valid_ || rect.isEmpty() || !normalized.adjusted(-edgeTolerance, -edgeTolerance, edgeTolerance, edgeTolerance).contains(rect)) {
                    valid_ = false;
                    break;
                }
                const auto box = rect.intersected(normalized);
                boxes.append({box.x() * image.width(), box.y() * image.height(),
                              box.width() * image.width(), box.height() * image.height()});
            }
        }
        if (!valid_) message(QStringLiteral("现有标签无法读取或不是单类别 YOLO 格式，已保留原文件。"));
    } else {
        message(QStringLiteral("图片无法解码。"));
    }
    canvas_->load(valid_ ? image : QImage{}, boxes);
    updateState();
}

bool AnnotationPage::save() {
    if (!valid_ || row_ < 0) return false;
    const auto path = labelPath();
    const QDir dir = QFileInfo(path).dir();
    QByteArray labels;
    const auto size = canvas_->sceneRect().size();
    for (const auto &box : canvas_->boxes) {
        labels += QStringLiteral("0 %1 %2 %3 %4\n")
            .arg(box.center().x()/size.width(), 0, 'f', 8).arg(box.center().y()/size.height(), 0, 'f', 8)
            .arg(box.width()/size.width(), 0, 'f', 8).arg(box.height()/size.height(), 0, 'f', 8).toUtf8();
    }
    if (!dir.mkpath(".") || !atomicWrite(path, labels)) {
        message(QStringLiteral("无法保存标签，请检查目录权限。"));
        return false;
    }
    dirty_ = false;
    updateState();
    message(recordSave() ? QStringLiteral("已保存 %1 个目标框。").arg(canvas_->boxes.size())
                         : QStringLiteral("标签已保存。业务库写入失败，请检查数据库目录后重试保存。"));
    return true;
}

bool AnnotationPage::recordSave() {
    const auto connection = QUuid::createUuid().toString(QUuid::Id128);
    bool result = false;
    if (!QFileInfo(database_).dir().mkpath(".")) return false;
    {
        auto db = QSqlDatabase::addDatabase("QSQLITE", connection);
        db.setDatabaseName(database_);
        db.setConnectOptions("QSQLITE_BUSY_TIMEOUT=5000");
        if (db.open()) {
            QSqlQuery query(db);
            QFile schema(schema_);
            bool initialized = schema.open(QIODevice::ReadOnly);
            if (initialized) {
                for (const auto &statement : QString::fromUtf8(schema.readAll()).split(';')) {
                    if (!statement.trimmed().isEmpty() && !query.exec(statement)) {
                        initialized = false;
                        break;
                    }
                }
            }
            if (initialized && db.transaction()) {
                query.prepare("INSERT INTO datasets(path,name,stats,updated_at) VALUES(?,?,'{}',datetime('now','localtime')) ON CONFLICT(path) DO NOTHING");
                query.addBindValue(QDir::toNativeSeparators(root_));
                query.addBindValue(QFileInfo(root_).fileName());
                if (query.exec()) {
                    query.prepare("INSERT INTO annotation_events(dataset_id,actor_id,image_path,box_count,saved_at) "
                                  "SELECT id,1,?,?,datetime('now','localtime') FROM datasets WHERE path=?");
                    query.addBindValue(files_[row_]);
                    query.addBindValue(int(canvas_->boxes.size()));
                    query.addBindValue(QDir::toNativeSeparators(root_));
                    if (query.exec() && query.numRowsAffected() == 1) result = db.commit();
                }
                if (!result) db.rollback();
            }
        }
    }
    QSqlDatabase::removeDatabase(connection);
    return result;
}

void AnnotationPage::updateState() {
    save_->setEnabled(valid_);
    remove_->setEnabled(valid_ && canvas_->canRemove());
    undo_->setEnabled(valid_ && canvas_->canUndo());
    previous_->setEnabled(row_ > 0);
    next_->setEnabled(row_ >= 0 && row_ + 1 < files_.size());
    imageInfo_->setText(row_ < 0 ? QStringLiteral("请选择数据集") :
        QStringLiteral("%1 / %2  ·  %3  ·  %4 个框%5").arg(row_+1).arg(files_.size())
            .arg(QFileInfo(files_[row_]).fileName()).arg(canvas_->boxes.size())
            .arg(dirty_ ? QStringLiteral("  ·  未保存") : QString{}));
}
