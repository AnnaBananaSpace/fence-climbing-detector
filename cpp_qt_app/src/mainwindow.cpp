#include "mainwindow.h"
#include "visuals.h"
#include "home_page.h"
#include "history_page.h"
#include "annotation_page.h"
#include <QUuid>

#include <QButtonGroup>
#include <QCloseEvent>
#include <QComboBox>
#include <QDesktopServices>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QMenuBar>
#include <QStatusBar>
#include <QToolBar>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QSpinBox>
#include <QSlider>
#include <QCheckBox>
#include <QScrollArea>
#include <QStackedWidget>
#include <QStandardPaths>
#include <QTableWidget>
#include <QUrl>
#include <QVBoxLayout>

namespace {
QLabel *label(const QString &text, const char *role = nullptr) {
    auto *widget = new QLabel(text);
    widget->setTextFormat(Qt::PlainText);
    if (role) widget->setObjectName(role);
    return widget;
}

QWidget *card(QVBoxLayout *&layout, const QString &title = {}) {
    auto *frame = new QFrame;
    frame->setObjectName("panel");
    layout = new QVBoxLayout(frame);
    layout->setContentsMargins(15, 14, 15, 14);
    layout->setSpacing(8);
    if (!title.isEmpty()) layout->addWidget(label(title, "section"));
    return frame;
}

QWidget *pathField(QLineEdit *&input, const QString &path, const QString &filter = {}) {
    auto *field = new QWidget;
    auto *row = new QHBoxLayout(field);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(6);
    input = new QLineEdit(QDir::toNativeSeparators(path));
    input->setMinimumWidth(135);
    input->setCursorPosition(input->text().size());
    input->setToolTip(input->text());
    auto *choose = new QPushButton(QStringLiteral("浏览"));
    row->addWidget(input, 1);
    row->addWidget(choose);
    QObject::connect(input, &QLineEdit::textChanged, input, &QLineEdit::setToolTip);
    QObject::connect(choose, &QPushButton::clicked, field, [field, edit = input, filter] {
        const QFileInfo info(edit->text());
        const auto initial = info.isDir() ? info.absoluteFilePath() : info.absolutePath();
        const auto path = filter.isEmpty()
            ? QFileDialog::getExistingDirectory(field, QStringLiteral("选择文件夹"), initial)
            : QFileDialog::getOpenFileName(field, QStringLiteral("选择文件"), initial, filter);
        if (!path.isEmpty()) edit->setText(QDir::toNativeSeparators(path));
    });
    return field;
}

QComboBox *sizes() {
    auto *box = new QComboBox;
    box->addItems({"320", "416", "512", "640"});
    box->setCurrentText("640");
    return box;
}

QSpinBox *number(int low, int high, int value) {
    auto *box = new QSpinBox;
    box->setRange(low, high);
    box->setValue(value);
    return box;
}

QFormLayout *form(QVBoxLayout *layout) {
    auto *result = new QFormLayout;
    result->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    result->setVerticalSpacing(7);
    layout->addLayout(result);
    return result;
}

QTableWidget *table(const QStringList &headers) {
    auto *result = new QTableWidget(0, headers.size());
    result->setHorizontalHeaderLabels(headers);
    result->setEditTriggers(QAbstractItemView::NoEditTriggers);
    result->setSelectionBehavior(QAbstractItemView::SelectRows);
    result->setSelectionMode(QAbstractItemView::SingleSelection);
    result->verticalHeader()->hide();
    result->verticalHeader()->setDefaultSectionSize(27);
    result->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    result->setShowGrid(false);
    return result;
}

void addRow(QTableWidget *table, const QStringList &values) {
    const int row = table->rowCount();
    table->insertRow(row);
    for (int column = 0; column < values.size(); ++column) {
        auto *item = new QTableWidgetItem(values[column]);
        item->setTextAlignment(Qt::AlignCenter);
        item->setToolTip(values[column]);
        table->setItem(row, column, item);
    }
}

QString formatMetric(const QJsonObject &data, const char *key, int digits = 4) {
    const auto value = data.value(key);
    return value.isDouble() ? QString::number(value.toDouble(), 'f', digits) : QStringLiteral("—");
}

QString latestWeight(const QString &root) {
    const auto entries = QDir(root + "/models").entryInfoList({"climb_*.pt"}, QDir::Files, QDir::Time);
    return entries.isEmpty() ? QString{} : entries.first().absoluteFilePath();
}

QString pathText(const QLineEdit *field) {
    return QDir::fromNativeSeparators(field->text().trimmed());
}

const QString weightsFilter = QStringLiteral("YOLO 权重 (*.pt)");
const QString modelFilter = QStringLiteral("检测模型 (*.onnx *.pt)");
const QString imageFilter = QStringLiteral("图片 (*.jpg *.jpeg *.png *.bmp *.webp)");
}

PyRunner *installMonitor(QStackedWidget *,QString,QString);
MainWindow::MainWindow(const QString &root) : root_(root) {
    setWindowTitle(QStringLiteral("围栏翻越智能检测与预警系统 3.0"));
    resize(1220, 814);
    setMinimumSize(970, 650);
    const auto desktop = QStandardPaths::writableLocation(QStandardPaths::DesktopLocation)
        + QStringLiteral("/翻越围栏+512张");
    const auto bundled = root_ + "/datasets/course-demo";
    const auto folders = QDir(desktop).entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot);
    const auto localData = qEnvironmentVariable("CLIMBTRAINER_DATASET");
    defaultDataset_ = folders.size() == 1 && QFileInfo::exists(folders.first().filePath() + "/data.yaml")
        ? folders.first().absoluteFilePath()
        : root_ + QStringLiteral("/datasets/翻越围栏climbing-detection.v1i.yolov8");

    if (QFileInfo::exists(bundled + "/data.yaml")) defaultDataset_ = bundled;
    if (!localData.isEmpty()) defaultDataset_ = localData;

    database_ = qEnvironmentVariable("CLIMBTRAINER_DB", root_ + "/data/business.sqlite3");
    runner_ = new PyRunner(this);
    settler_ = new PyRunner(this);
    auto *shell = new QWidget;
    shell->setObjectName("shell");
    setCentralWidget(shell);
    setStyleSheet(QString::fromLatin1(theme));
    auto *layout = new QHBoxLayout(shell);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);
    auto *sidebar = new QWidget;
    sidebar->setObjectName("sidebar");
    sidebar->setFixedWidth(183);
    auto *nav = new QVBoxLayout(sidebar);
    nav->setContentsMargins(16, 29, 16, 20);
    nav->setSpacing(5);
    nav->addWidget(label(QStringLiteral("围栏检测"), "brand"));
    nav->addWidget(label(QStringLiteral("智能监测  /  3.0"), "muted"));
    nav->addSpacing(6);
    auto *group = new QButtonGroup(this);
    stack_ = new QStackedWidget;
    auto openPage = [this](ToolPage page) { stack_->setCurrentIndex(static_cast<int>(page)); };
    stack_->addWidget(makeHomePage(openPage, [this, openPage] {
        if (active_ != &infer_) mode_->setCurrentIndex(0);
        openPage(ToolPage::Detect);
    }));
    stack_->addWidget(makeTrain());
    stack_->addWidget(makeQuant());
    stack_->addWidget(makeInfer());
    history_ = new HistoryPage(root_, database_, defaultDataset_);
    stack_->addWidget(history_);
    annotation_ = new AnnotationPage(defaultDataset_, database_, root_ + "/db/schema.sql", this);
    stack_->addWidget(annotation_);
    monitor_ = installMonitor(stack_,root_,database_);
    const QStringList tabs{QStringLiteral("首页"), QStringLiteral("模型训练"),
                           QStringLiteral("模型量化"), QStringLiteral("检测与评估"),
                           QStringLiteral("业务数据"), QStringLiteral("图像标注"),QStringLiteral("智能监测"),QStringLiteral("记录与模型")};
    for (int i = 0; i < tabs.size(); ++i) {
        auto *button = new QPushButton(tabs[i]);
        button->setProperty("nav", true);
        button->setCheckable(true);
        group->addButton(button, i);
        nav->addWidget(button);
    }
    group->button(0)->setChecked(true);
    connect(group, &QButtonGroup::idClicked, stack_, &QStackedWidget::setCurrentIndex);
    connect(stack_, &QStackedWidget::currentChanged, group, [group](int index) {
        if (auto *button = group->button(index)) button->setChecked(true);
    });
    nav->addStretch();
    activity_ = label(QStringLiteral("●  就绪"), "muted");
    nav->addWidget(activity_);
    layout->addWidget(sidebar);
    layout->addWidget(stack_, 1);

    auto *fileMenu = menuBar()->addMenu(QStringLiteral("文件"));
    fileMenu->addAction(QStringLiteral("打开项目目录"), this, [this] { QDesktopServices::openUrl(QUrl::fromLocalFile(root_)); });
    fileMenu->addSeparator();
    fileMenu->addAction(QStringLiteral("退出"), QKeySequence::Quit, this, &QWidget::close);
    auto *viewMenu = menuBar()->addMenu(QStringLiteral("视图"));
    auto *tools = addToolBar(QStringLiteral("检测流程"));
    tools->setMovable(false);
    for (int index : {0, 5, 1, 2, 3, 6, 7, 4}) {
        auto *action = viewMenu->addAction(tabs[index], this, [this, index] { stack_->setCurrentIndex(index); });
        if (index != 4) tools->addAction(action);
    }
    auto *help = menuBar()->addMenu(QStringLiteral("帮助"));
    help->addAction(QStringLiteral("关于"), this, [this] {
        QMessageBox::about(this, QStringLiteral("关于围栏检测"),
                           QStringLiteral("围栏翻越智能检测与预警系统 3.0\n工程案例课程项目 · 课程项目组\n使用 Qt 与 Ultralytics YOLO"));
    });
    statusBar()->showMessage(QStringLiteral("就绪"));
    statusBar()->addPermanentWidget(label(QStringLiteral("© 2026 课程项目组 · 工程案例")));
    connect(annotation_, &AnnotationPage::notice, this, [this](const QString &message) {
        statusBar()->showMessage(message, 5500);
    });
    connect(stack_, &QStackedWidget::currentChanged, this, [this, tabs](int index) {
        statusBar()->showMessage(tabs.value(index));
    });

    connect(runner_, &PyRunner::logLine, this, [this](const QString &line) {
        if (active_) active_->log->appendPlainText(line);
    });
    connect(runner_, &PyRunner::progress, this, [this](int value, int total) {
        if (!active_ || total < 1) return;
        active_->progress->setRange(0, total);
        active_->progress->setValue(value);
        if (active_->stop->isEnabled()) {
            const auto message = active_ == &train_ ? QStringLiteral("已完成 %1 / %2 轮 · 验证指标已更新")
                                                     : QStringLiteral("运行中 · %1 / %2");
            active_->status->setText(message.arg(value).arg(total));
        }
    });
    connect(runner_, &PyRunner::stage, this, [this](const QJsonObject &data) {
        if (!active_ || !active_->stop->isEnabled()) return;
        if (active_ == &infer_ && data.value("preview_boxes").isArray()) {
            previewBoxes_ = data.value("preview_boxes").toArray();
            hasCandidates_ = true;
        }
        const auto message = data.value("message").toString();
        if (!message.isEmpty()) active_->status->setText(message);
        const int total = data.value("total").toInt();
        if (total > 0) {
            active_->progress->setRange(0, total);
            active_->progress->setValue(data.value("current").toInt());
        }
    });
    connect(runner_, &PyRunner::metrics, this, [this](const QJsonObject &data) {
        if (active_ != &train_) return;
        const int epoch = data.value("epoch").toInt();
        const int rows = trainTable_->rowCount();
        if (rows && trainTable_->item(rows - 1, 0)->text().toInt() >= epoch) return;
        addRow(trainTable_, {QString::number(epoch), formatMetric(data, "metrics/mAP50(B)"),
            formatMetric(data, "metrics/mAP50-95(B)"), formatMetric(data, "metrics/precision(B)"), formatMetric(data, "metrics/recall(B)"),formatMetric(data,"train/loss")});
        trainTable_->scrollToBottom();
        if (data.contains("metrics/mAP50(B)") && data.contains("metrics/mAP50-95(B)"))
            plot_->append(epoch, data.value("metrics/mAP50(B)").toDouble(), data.value("metrics/mAP50-95(B)").toDouble(),data.value("metrics/precision(B)").toDouble(),data.value("metrics/recall(B)").toDouble(),data.value("train/loss").toDouble());
    });
    connect(runner_, &PyRunner::finished, this, &MainWindow::finish);
    connect(settler_, &PyRunner::finished, this, [this](const QJsonObject &result) {
        for (auto *task : {&train_, &quant_, &infer_}) task->start->setEnabled(true);
        if (result.value("state").toString() != "success")
            activity_->setText(QStringLiteral("●  数据库更新失败"));
        if (history_->isVisible()) history_->refresh();
        if (closing_) close();
    });
}

MainWindow::TaskPage MainWindow::makePage(const QString &title, const QString &description,
                                         const QString &action) {
    TaskPage page;
    page.page = new QWidget;
    auto *layout = new QVBoxLayout(page.page);
    layout->setContentsMargins(23, 20, 23, 18);
    layout->setSpacing(8);
    layout->addWidget(label(title, "heading"));
    layout->addWidget(label(description, "muted"));
    layout->addSpacing(6);
    page.body = new QVBoxLayout;
    page.body->setSpacing(8);
    layout->addLayout(page.body, 1);
    auto *actions = new QHBoxLayout;
    page.start = new QPushButton(action);
    page.start->setProperty("primary", true);
    page.stop = new QPushButton(QStringLiteral("停止"));
    page.open = new QPushButton(QStringLiteral("打开输出"));
    page.stop->setEnabled(false);
    page.open->setEnabled(false);
    page.status = label(QStringLiteral("就绪"));
    page.status->setWordWrap(true);
    actions->addWidget(page.start);
    actions->addWidget(page.stop);
    actions->addWidget(page.open);
    actions->addSpacing(6);
    actions->addWidget(page.status, 1);
    layout->addLayout(actions);
    page.progress = new QProgressBar;
    page.progress->setTextVisible(false);
    page.progress->setFixedHeight(5);
    page.progress->setValue(0);
    layout->addWidget(page.progress);
    auto *toggle = new QPushButton(QStringLiteral("查看运行日志"));
    toggle->setCheckable(true);
    layout->addWidget(toggle, 0, Qt::AlignLeft);
    page.log = new QPlainTextEdit;
    page.log->setReadOnly(true);
    page.log->setLineWrapMode(QPlainTextEdit::NoWrap);
    page.log->setMaximumBlockCount(1200);
    page.log->setMaximumHeight(110);
    page.log->hide();
    layout->addWidget(page.log);
    connect(toggle, &QPushButton::toggled, page.log, &QWidget::setVisible);
    connect(toggle, &QPushButton::toggled, toggle, [toggle](bool show) {
        toggle->setText(show ? QStringLiteral("收起运行日志") : QStringLiteral("查看运行日志"));
    });
    return page;
}

void MainWindow::bind(TaskPage &page) {
    connect(page.stop, &QPushButton::clicked, this, [this, &page] {
        page.stop->setEnabled(false);
        page.status->setText(QStringLiteral("正在停止，等待当前步骤结束…"));
        runner_->stop();
    });
    connect(page.open, &QPushButton::clicked, this, [&page] {
        QDesktopServices::openUrl(QUrl::fromLocalFile(page.output));
    });
}

QWidget *MainWindow::makeTrain() {
    train_ = makePage(QStringLiteral("模型训练"),
        QStringLiteral("选择 YOLO 数据集和初始权重，实时查看验证指标。"), QStringLiteral("开始训练"));
    bind(train_);
    auto *row = new QHBoxLayout;
    row->setSpacing(12);
    QVBoxLayout *settings, *results;
    train_.settings = card(settings, QStringLiteral("训练配置"));
    auto *config = form(settings);
    config->addRow(QStringLiteral("数据集"), pathField(dataset_, defaultDataset_));
    config->addRow(QStringLiteral("初始权重"), pathField(weights_, QFileInfo::exists(root_ + "/models/climb_course.pt") ? root_ + "/models/climb_course.pt" : QString{}, weightsFilter));
    weights_->setPlaceholderText(QStringLiteral("可选 · 默认随机初始化"));
    auto *epochs = number(1, 1000, 3);
    auto *batch = number(1, 64, 4);
    auto *size = sizes();
    auto *rate = new QDoubleSpinBox;
    rate->setDecimals(5);
    rate->setRange(0.00001, 1);
    rate->setSingleStep(0.0001);
    rate->setValue(0.0001);
    auto *device = new QComboBox;
    device->addItem(QStringLiteral("自动选择"), "auto");
    device->addItem("CPU", "cpu");
    device->addItem("CUDA GPU 0", "0");
    config->addRow(QStringLiteral("训练轮数"), epochs);
    config->addRow(QStringLiteral("批量大小"), batch);
    config->addRow(QStringLiteral("输入尺寸"), size);
    config->addRow(QStringLiteral("初始学习率"), rate);
    config->addRow(QStringLiteral("计算设备"), device);
    auto *hint = label(QStringLiteral("演示集仅适合验证流程。小样本请保留初始权重，新模型应在独立数据上复核。"), "muted");
    hint->setWordWrap(true);
    settings->addWidget(hint);
    settings->addStretch();
    train_.settings->setMinimumWidth(335);
    row->addWidget(train_.settings, 4);
    auto *right = card(results, QStringLiteral("验证指标"));
    auto *legend = label(QStringLiteral("<span style='color:#4ce2cb'>● mAP50</span>　"
                                         "<span style='color:#81a9ff'>● mAP50–95</span>"));
    legend->setTextFormat(Qt::RichText);
    auto curves=new QComboBox;
    curves->addItems({"mAP","Precision / Recall","Loss"});
    auto legendRow=new QHBoxLayout;
    legendRow->addWidget(legend,1);legendRow->addWidget(curves);
    results->addLayout(legendRow);
    connect(curves,&QComboBox::currentIndexChanged,this,[this,legend](int i){
        plot_->showCurve(i);
        legend->setText(QStringList{"<font color='#4ce2cb'>● mAP50</font>　<font color='#81a9ff'>● mAP50–95</font>","<font color='#4ce2cb'>● Precision</font>　<font color='#81a9ff'>● Recall</font>","<font color='#4ce2cb'>● 训练损失合计</font>"}[i]);
    });
    plot_ = new Plot;
    results->addWidget(plot_, 3);
    trainTable_ = table({QStringLiteral("轮次"), "mAP50", "mAP50–95", "Precision", "Recall", "Loss"});
    trainTable_->setMinimumHeight(100);
    results->addWidget(trainTable_, 2);
    row->addWidget(right, 6);
    train_.body->addLayout(row, 1);

    connect(train_.start, &QPushButton::clicked, this, [=] {
        const auto data = pathText(dataset_);
        const auto weights = pathText(weights_);
        if (!QFileInfo(data).isDir()) return failInput(train_, QStringLiteral("请选择有效的数据集文件夹。"));
        if (!weights.isEmpty() && !QFileInfo(weights).isFile())
            return failInput(train_, QStringLiteral("初始权重文件不存在。"));
        trainTable_->setRowCount(0);
        plot_->reset(epochs->value());
        start(train_, "train_script.py", {"--datasets", data, "--weights",
              weights.isEmpty() ? QStringLiteral("yolo11n.yaml") : weights,
              "--epochs", QString::number(epochs->value()), "--batch", QString::number(batch->value()),
              "--imgsz", size->currentText(), "--lr0", QString::number(rate->value(), 'f', 5),
              "--device", device->currentData().toString()});
    });
    return train_.page;
}

QWidget *MainWindow::makeQuant() {
    quant_ = makePage(QStringLiteral("模型量化"),
        QStringLiteral("导出同一权重的 FP32 和 INT8 ONNX 模型，并在 CPU 上校验。"), QStringLiteral("开始量化"));
    bind(quant_);
    QVBoxLayout *settings, *results;
    quant_.settings = card(settings, QStringLiteral("导出配置"));
    auto *config = form(settings);
    config->addRow(QStringLiteral("PT 权重"), pathField(quantModel_, QFileInfo::exists(root_ + "/models/climb_course.pt") ? root_ + "/models/climb_course.pt" : latestWeight(root_), weightsFilter));
    auto *size = sizes();
    config->addRow(QStringLiteral("导出尺寸"), size);
    quant_.body->addWidget(quant_.settings);
    auto *right = card(results, QStringLiteral("导出结果"));
    quantResult_ = label(QStringLiteral("等待导出"), "result");
    quantResult_->setAlignment(Qt::AlignCenter);
    quantResult_->setWordWrap(true);
    results->addStretch();
    results->addWidget(quantResult_);
    auto *steps = label(QStringLiteral("导出 FP32   →   动态 INT8 量化   →   CPU 推理校验"), "muted");
    steps->setAlignment(Qt::AlignCenter);
    results->addWidget(steps);
    sizeChart_ = new QWidget;
    auto *sizeRows = new QFormLayout(sizeChart_);
    sizeRows->setContentsMargins(30, 6, 30, 6);
    sizeRows->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    sizeRows->setVerticalSpacing(13);
    fp32Bar_ = new QProgressBar;
    int8Bar_ = new QProgressBar;
    for (auto *bar : {fp32Bar_, int8Bar_}) {
        bar->setTextVisible(false);
        bar->setFixedHeight(13);
    }
    fp32Bar_->setStyleSheet("QProgressBar::chunk {background:#81a9ff;}");
    sizeRows->addRow("FP32", fp32Bar_);
    sizeRows->addRow("INT8", int8Bar_);
    results->addWidget(sizeChart_);
    sizeChart_->hide();
    useExport_ = new QPushButton(QStringLiteral("用本次导出的模型对比"));
    useExport_->hide();
    results->addWidget(useExport_, 0, Qt::AlignHCenter);
    connect(useExport_, &QPushButton::clicked, this, [this] {
        if (active_) return;
        mode_->setCurrentIndex(1);
        modelA_->setText(QDir::toNativeSeparators(exportFp32_));
        modelB_->setText(QDir::toNativeSeparators(exportInt8_));
        stack_->setCurrentWidget(infer_.page);
    });
    results->addStretch();
    quant_.body->addWidget(right, 1);
    connect(quant_.start, &QPushButton::clicked, this, [=] {
        const auto weight = pathText(quantModel_);
        if (!QFileInfo(weight).isFile()) return failInput(quant_, QStringLiteral("请选择有效的 PT 权重文件。"));
        sizeChart_->hide();
        useExport_->hide();
        quantResult_->setText(QStringLiteral("正在生成模型…"));
        start(quant_, "quantize_script.py", {"--model", weight, "--imgsz", size->currentText()});
    });
    return quant_.page;
}

QWidget *MainWindow::makeInfer() {
    infer_ = makePage(QStringLiteral("检测与评估"),
        QStringLiteral("对单张图片画框检测，或在同一验证集对比两个模型。"), QStringLiteral("开始检测"));
    bind(infer_);
    auto *row = new QHBoxLayout;
    row->setSpacing(12);
    QVBoxLayout *settings, *results;
    infer_.settings = card(settings, QStringLiteral("检测配置"));
    infer_.settings->setMinimumWidth(350);
    auto *config = form(settings);
    mode_ = new QComboBox;
    mode_->addItems({QStringLiteral("单图检测"), QStringLiteral("验证集对比")});
    config->addRow(QStringLiteral("运行模式"), mode_);
    const auto legacyFp32 = root_ + "/models/climb_20261030_145010.onnx";
    const auto legacyInt8 = root_ + "/models/quant/climb_20261030_145010_101810_int8.onnx";
    QString fp32 = QFileInfo::exists(legacyFp32) ? legacyFp32 : latestWeight(root_);
    QString int8 = QFileInfo::exists(legacyInt8) ? legacyInt8 : QString{};
    const auto exports = QDir(root_ + "/models/quant").entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Time);
    for (const auto &entry : exports) {
        const auto available = QDir(entry.filePath()).entryList({"*_int8.onnx"}, QDir::Files);
        if (available.isEmpty()) continue;
        const auto name = available.first();
        const auto pair = entry.filePath() + "/" + name.chopped(10) + ".onnx";
        if (!QFileInfo::exists(pair)) continue;
        fp32 = pair;
        int8 = entry.filePath() + "/" + name;
        break;
    }
    const auto course = root_ + "/models/quant/course-pair/climb_course.onnx";
    const auto compact = root_ + "/models/quant/course-pair/climb_course_int8.onnx";
    if (QFileInfo(course).isFile()) {
        fp32 = course;
        int8 = QFileInfo(compact).isFile() ? compact : QString{};
    }
    config->addRow(QStringLiteral("检测模型"), pathField(modelA_, fp32, modelFilter));
    modelA_->setObjectName("detectionModel");
    const QDir demo(defaultDataset_ + "/train/images");
    const auto images = demo.entryList({"*.jpg", "*.png"}, QDir::Files, QDir::Name);
    const auto sample = images.isEmpty() ? QString{} : demo.filePath(images.first());
    auto *imageField = pathField(source_, sample, imageFilter);
    source_->setObjectName("detectionImage");
    sourceLabel_ = label(QStringLiteral("待检测图片"));
    config->addRow(sourceLabel_, imageField);
    auto *size = sizes();
    config->addRow(QStringLiteral("动态输入尺寸"), size);
    auto *thresholdRow = new QWidget;
    auto *thresholdLayout = new QHBoxLayout(thresholdRow);
    thresholdLayout->setContentsMargins(0, 0, 0, 0);
    auto *slider = new QSlider(Qt::Horizontal);
    slider->setObjectName("thresholdSlider");
    slider->setRange(1, 99);
    slider->setValue(40);
    slider->setStyleSheet("QSlider::groove:horizontal{height:5px;background:#31485e;border-radius:2px;}"
                          "QSlider::sub-page:horizontal{background:#4ce2cb;border-radius:2px;}"
                          "QSlider::handle:horizontal{background:#b2fcf0;width:14px;margin:-5px 0;border-radius:7px;}");
    confidence_ = new QDoubleSpinBox;
    confidence_->setObjectName("thresholdValue");
    confidence_->setRange(0.01, 0.99);
    confidence_->setSingleStep(0.01);
    confidence_->setValue(0.40);
    confidence_->setMinimumWidth(80);
    thresholdLayout->addWidget(slider, 1);
    thresholdLayout->addWidget(confidence_);
    config->addRow(QStringLiteral("置信度阈值"), thresholdRow);
    connect(slider, &QSlider::valueChanged, this, [this](int v) { confidence_->setValue(v / 100.0); });
    connect(confidence_, &QDoubleSpinBox::valueChanged, this, [this, slider](double v) {
        slider->setValue(qRound(v * 100));
        if (mode_->currentIndex() == 0) filterPreview();
        else clearDetection();
    });

    comparisonFields_ = new QWidget;
    auto *comparisonLayout = new QVBoxLayout(comparisonFields_);
    comparisonLayout->setContentsMargins(0, 0, 0, 0);
    auto *comparison = form(comparisonLayout);
    comparison->addRow(QStringLiteral("对照模型"), pathField(modelB_, int8, modelFilter));
    comparison->addRow(QStringLiteral("评估数据集"), pathField(evalDataset_, defaultDataset_));
    comparison->addRow(QStringLiteral("划分配置"), pathField(evalConfig_, {}, QStringLiteral("YOLO 配置 (*.yaml *.yml)")));
    evalConfig_->setPlaceholderText(QStringLiteral("可选，使用已有划分"));
    auto *samples = number(1, 512, 16);
    comparison->addRow(QStringLiteral("测速张数"), samples);
    settings->addWidget(comparisonFields_);
    comparisonFields_->hide();
    auto *courseButton = new QPushButton(QStringLiteral("使用课程模型"));
    if (!QFileInfo(course).isFile()) courseButton->hide();
    connect(courseButton, &QPushButton::clicked, this, [=] {
        modelA_->setText(QDir::toNativeSeparators(course));
        if (QFileInfo(compact).isFile()) modelB_->setText(QDir::toNativeSeparators(compact));
        confidence_->setValue(0.40);
        size->setCurrentText("640");
    });
    courseButton->setToolTip(QStringLiteral("选择课程模型，阈值恢复 0.40，保留当前图片"));
    auto *mirror = new QCheckBox(QStringLiteral("镜像复检"));
    mirror->setToolTip(QStringLiteral("将原图和水平翻转图各检测一次，再合并同类重叠框。耗时会增加。"));
    connect(courseButton, &QPushButton::clicked, mirror, [mirror] { mirror->setChecked(false); });
    connect(mirror, &QCheckBox::toggled, this, &MainWindow::clearDetection);
    auto *options = new QHBoxLayout;
    options->addWidget(courseButton,1);
    const auto augmented = root_ + "/models/robust/climb_augmented.onnx";
    auto *augButton = new QPushButton(QStringLiteral("增强模型"));
    augButton->setToolTip(QStringLiteral("切换到增强训练权重，保留图片和当前阈值。验证集对比时以课程模型为对照。"));
    augButton->setVisible(QFileInfo(augmented).isFile());
    connect(augButton, &QPushButton::clicked, this, [=] {
        modelA_->setText(QDir::toNativeSeparators(augmented));
        if (QFileInfo(course).isFile()) modelB_->setText(QDir::toNativeSeparators(course));
        size->setCurrentText("640");
    });
    options->addWidget(augButton,1);
    auto *lightFix = new QCheckBox(QStringLiteral("暗图补偿"));
    lightFix->setObjectName("autoExposure");
    lightFix->setToolTip(QStringLiteral("仅在图像平均灰度低于 70 时尝试提亮，最多放大 3.2 倍。"));
    connect(lightFix, &QCheckBox::toggled, this, &MainWindow::clearDetection);
    auto *extras = new QHBoxLayout;
    extras->addWidget(mirror);
    extras->addWidget(lightFix);
    settings->addLayout(options);
    settings->addLayout(extras);
    reviewButton_ = new QPushButton(QStringLiteral("逐图复核"));
    reviewButton_->hide();
    auto *reviewRow = new QHBoxLayout;
    auto *openReport = new QPushButton(QStringLiteral("查看课程实测"));
    const auto courseReport = root_ + "/docs/review.html";
    if (!QFileInfo::exists(courseReport)) openReport->hide();
    connect(openReport,&QPushButton::clicked,this,[courseReport] {
        QDesktopServices::openUrl(QUrl::fromLocalFile(courseReport));
    });
    connect(reviewButton_,&QPushButton::clicked,this,[this] {
        if (QFileInfo::exists(reviewFile_)) QDesktopServices::openUrl(QUrl::fromLocalFile(reviewFile_));
    });
    reviewRow->addWidget(openReport);
    const auto augmentedReport = root_ + "/docs/augmented.html";
    auto *augResults = new QPushButton(QStringLiteral("增强前后对比"));
    augResults->setVisible(QFileInfo(augmentedReport).isFile());
    connect(augResults, &QPushButton::clicked, this, [augmentedReport] {
        QDesktopServices::openUrl(QUrl::fromLocalFile(augmentedReport));
    });
    reviewRow->addWidget(augResults);
    settings->addLayout(reviewRow);
    auto *hint = label(QStringLiteral("先检测一次，再拖动阈值实时筛选。固定尺寸 ONNX 使用模型自身尺寸。"), "muted");
    hint->setWordWrap(true);
    settings->addWidget(hint);
    settings->addStretch();
    auto *scroll = new QScrollArea;
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidgetResizable(true);
    scroll->setMinimumWidth(375);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    settings->setSizeConstraint(QLayout::SetMinimumSize);
    scroll->setWidget(infer_.settings);
    row->addWidget(scroll, 4);

    auto *right = card(results);
    previewTitle_ = label(sample.isEmpty() ? QStringLiteral("图像预览") : QStringLiteral("待检测原图"), "section");
    auto *titleRow = new QHBoxLayout;
    titleRow->addWidget(previewTitle_, 1);
    titleRow->addWidget(reviewButton_);
    results->addLayout(titleRow);
    scoreHint_ = label({}, "muted");
    scoreHint_->setWordWrap(true);
    scoreHint_->hide();
    results->addWidget(scoreHint_);
    preview_ = new Preview;
    preview_->showImage(sample);
    results->addWidget(preview_, 1);
    row->addWidget(right, 6);
    infer_.body->addLayout(row, 1);
    inferTable_ = table({QStringLiteral("模型"), QStringLiteral("体积 MiB"), QStringLiteral("耗时 ms"),
                         "FPS", "mAP50", "mAP50–95", QStringLiteral("示例目标数")});
    inferTable_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Interactive);
    inferTable_->setColumnWidth(0, 235);
    inferTable_->setFixedHeight(88);
    inferTable_->hide();
    infer_.body->addWidget(inferTable_);

    for (auto *input : {modelA_, source_})
        connect(input, &QLineEdit::textChanged, this, &MainWindow::clearDetection);
    for (auto *input : {modelB_, evalDataset_, evalConfig_})
        connect(input, &QLineEdit::textChanged, this, [this] {
            if (mode_->currentIndex() == 1) clearDetection();
        });
    connect(size, &QComboBox::currentIndexChanged, this, &MainWindow::clearDetection);
    connect(samples, &QSpinBox::valueChanged, this, &MainWindow::clearDetection);
    connect(mode_, &QComboBox::currentIndexChanged, this, [=](int index) {
        config->setRowVisible(imageField, index == 0);
        comparisonFields_->setVisible(index != 0);
        mirror->setVisible(index == 0);
        lightFix->setVisible(index == 0);
        augButton->setVisible(index == 0 && QFileInfo(augmented).isFile());
        augResults->setVisible(index == 0 && QFileInfo(augmentedReport).isFile());
        openReport->setVisible(index == 0 && QFileInfo::exists(courseReport));
        courseButton->setVisible(index == 0 && QFileInfo(course).isFile());
        infer_.start->setText(index == 0 ? QStringLiteral("开始检测") : QStringLiteral("开始对比"));
        hint->setText(index == 0
            ? QStringLiteral("先检测一次，再拖动阈值实时筛选。固定尺寸 ONNX 使用模型自身尺寸。")
            : QStringLiteral("阈值筛选预测框，mAP 由验证流程独立计算。"));
        clearDetection();
    });
    connect(inferTable_, &QTableWidget::currentCellChanged, this, [this](int row, int, int, int) {
        updatePreview(row);
    });
    connect(infer_.start, &QPushButton::clicked, this, [=] {
        const auto first = pathText(modelA_);
        if (!QFileInfo(first).isFile()) return failInput(infer_, QStringLiteral("请选择有效的检测模型。"));
        QStringList args{"--models", first};
        if (mode_->currentIndex() == 0) {
            const auto path = pathText(source_);
            if (!QFileInfo(path).isFile()) return failInput(infer_, QStringLiteral("请选择有效的图片。"));
            args << "--image" << path;
            if (mirror->isChecked()) args << "--mirror";
            if (lightFix->isChecked()) args << "--auto-exposure";
        } else {
            const auto second = pathText(modelB_);
            const auto folder = pathText(evalDataset_);
            const auto yaml = pathText(evalConfig_);
            if (!QFileInfo(second).isFile() || QFileInfo(first) == QFileInfo(second))
                return failInput(infer_, QStringLiteral("请选择两个不同的模型。"));
            if (!yaml.isEmpty() && !QFileInfo(yaml).isFile())
                return failInput(infer_, QStringLiteral("划分配置文件不存在。"));
            if (yaml.isEmpty() && !QFileInfo(folder).isDir())
                return failInput(infer_, QStringLiteral("请选择有效的评估数据集。"));
            args << second << "--dataset-dir" << folder << "--samples" << QString::number(samples->value());
            if (!yaml.isEmpty()) args << "--data" << yaml;
        }
        confidence_->interpretText();
        args << "--imgsz" << size->currentText() << "--conf" << QString::number(confidence_->value(), 'f', 2);
        clearDetection();
        start(infer_, "infer_script.py", args);
    });
    return infer_.page;
}

void MainWindow::start(TaskPage &page, const QString &script, const QStringList &args) {
    if (active_ || settler_->busy()) return;
    active_ = &page;
    recordKey_ = QUuid::createUuid().toString(QUuid::WithoutBraces);
    for (auto *task : {&train_, &quant_, &infer_}) task->start->setEnabled(false);
    page.settings->setEnabled(false);
    page.stop->setEnabled(true);
    setOutput(page, {});
    page.log->clear();
    page.progress->setRange(0, 0);
    page.status->setStyleSheet({});
    page.status->setText(QStringLiteral("正在启动后台任务…"));
    activity_->setText(QStringLiteral("●  任务运行中"));
    statusBar()->showMessage(QStringLiteral("后台任务运行中"));
    runner_->start(root_ + "/py_scripts/" + script,
                   args + QStringList{"--db", database_, "--record-key", recordKey_}, root_);
}

void MainWindow::setOutput(TaskPage &page, const QString &path) {
    page.output = path;
    page.open->setEnabled(QFileInfo(path).isDir());
}

void MainWindow::failInput(TaskPage &page, const QString &error) {
    page.status->setStyleSheet("color:#ffad9f");
    page.status->setText(error);
}

void MainWindow::clearDetection() {
    inferenceResults_ = {};
    previewBoxes_ = {};
    reviewButton_->hide();
    reviewFile_.clear();
    hasCandidates_ = false;
    inferTable_->setRowCount(0);
    inferTable_->hide();
    scoreHint_->hide();
    infer_.log->clear();
    infer_.status->setStyleSheet({});
    infer_.status->setText(QStringLiteral("就绪"));
    infer_.progress->setValue(0);
    setOutput(infer_, {});
    const bool single = mode_->currentIndex() == 0;
    preview_->showImage(single ? pathText(source_) : QString{});
    previewTitle_->setText(single ? QStringLiteral("待检测原图") : QStringLiteral("验证图预览"));
}

void MainWindow::filterPreview() {
    if (inferenceResults_.isEmpty()) return;
    const auto result = inferenceResults_.first().toObject();
    const double threshold = confidence_->value();
    const bool saved = qRound(threshold * 100) == qRound(savedThreshold_ * 100);
    if (!saved && !hasCandidates_) return clearDetection();
    QJsonArray kept;
    double best = 0;
    for (const auto &item : previewBoxes_) {
        const double score = item.toObject().value("confidence").toDouble();
        best = qMax(best, score);
        if (float(score) > float(threshold)) kept.append(item);
    }
    if (saved) kept = result.value("boxes").toArray();
    preview_->setBoxes(kept);
    const auto thresholdText = QString::number(threshold, 'f', 2);
    previewTitle_->setText(QStringLiteral("%1  ·  %2 个目标  ·  阈值 %3")
        .arg(saved ? QStringLiteral("检测结果") : QStringLiteral("实时预览"))
        .arg(kept.size()).arg(thresholdText));
    if (inferTable_->item(0, 6)) inferTable_->item(0, 6)->setText(QString::number(kept.size()));
    inferTable_->setColumnHidden(2, !saved);
    QString tip;
    if (previewBoxes_.isEmpty()) {
        tip = QStringLiteral("未找到分数超过 0.01 的候选框。请检查图片或更换模型。");
    } else {
        tip = QStringLiteral("最高分 %1  ·  保留 %2 / %3 个候选框")
            .arg(QString::number(best, 'f', 4)).arg(kept.size()).arg(previewBoxes_.size());
        if (kept.isEmpty()) tip += QStringLiteral("  ·  可降低阈值");
    }
    scoreHint_->setText(tip);
    scoreHint_->show();
    infer_.status->setText(saved ? QStringLiteral("检测完成  ·  已保存本次结果")
        : QStringLiteral("仅预览，点击“开始检测”保存新结果。上次保存阈值 %1").arg(savedThreshold_, 0, 'f', 2));
    infer_.open->setEnabled(saved && QFileInfo(infer_.output).isDir());
}

void MainWindow::updatePreview(int row) {
    if (row < 0 || row >= inferenceResults_.size()) return;
    if (mode_->currentIndex() == 0) {
        filterPreview();
        return;
    }
    const auto result = inferenceResults_.at(row).toObject();
    preview_->showImage(result.value("sample_img").toString());
    previewTitle_->setText(QStringLiteral("示例图  ·  %1 个目标").arg(result.value("dets").toInt()));
    const auto q = result.value("quality").toObject();
    if (!q.isEmpty()) {
        scoreHint_->setText(QStringLiteral("验证集  ·  匹配 %1   误检 %2   漏检 %3   F1 %4")
            .arg(q.value("tp").toInt()).arg(q.value("fp").toInt()).arg(q.value("fn").toInt())
            .arg(formatMetric(q,"f1",3)));
        scoreHint_->show();
    }
}

void MainWindow::finish(const QJsonObject &status) {
    if (!active_) return;
    auto &page = *active_;
    active_ = nullptr;
    const auto state = status.value("state").toString();
    const bool success = state == "success";
    page.progress->setRange(0, 100);
    page.progress->setValue(success ? 100 : 0);
    page.stop->setEnabled(false);
    page.settings->setEnabled(true);
    if (success)
        for (auto *task : {&train_, &quant_, &infer_}) task->start->setEnabled(true);
    activity_->setText(QStringLiteral("●  就绪"));
    statusBar()->showMessage(QStringLiteral("后台任务已结束"), 6500);
    if (!success) {
        const auto message = state == "stopped" ? QStringLiteral("任务已停止。") : status.value("error").toString();
        if (state == "stopped") page.status->setText(message);
        else failInput(page, message);
        page.log->appendPlainText(message);
        if (&page == &quant_)
            quantResult_->setText(state == "stopped" ? QStringLiteral("量化已停止") : QStringLiteral("量化失败"));
    } else if (&page == &train_) {
        const auto data = status.value("data").toString();
        const auto model = status.value("model_path").toString();
        const auto metrics = status.value("metrics").toObject();
        page.status->setText(QStringLiteral("训练完成  ·  mAP50 %1  /  mAP50–95 %2")
                             .arg(formatMetric(metrics, "map50"), formatMetric(metrics, "map50_95")));
        setOutput(page, status.value("run_dir").toString());
        page.log->appendPlainText(QStringLiteral("请先核对新权重的检测效果，再在量化页手动选择。"));
        if (metrics.value("map50").toDouble() < 0.1) page.status->setText(QStringLiteral("训练完成，验证 mAP50 低于 0.10，请核对标注、初始权重和样本量。"));
        page.log->appendPlainText(QStringLiteral("最佳权重 %1\n数据划分 %2").arg(model, data));
    } else if (&page == &quant_) {
        const auto fp32 = status.value("fp32_path").toString();
        const auto int8 = status.value("int8_path").toString();
        exportFp32_ = fp32;
        exportInt8_ = int8;
        useExport_->show();
        quantResult_->setText(QStringLiteral("FP32  %1 MiB   →   INT8  %2 MiB")
                              .arg(formatMetric(status, "fp32_mb", 2), formatMetric(status, "int8_mb", 2)));
        page.status->setText(QStringLiteral("量化完成  ·  体积比 %1×  ·  CPU 校验通过")
                             .arg(formatMetric(status, "ratio", 2)));
        const int fullSize = qRound(status.value("fp32_mb").toDouble() * 100);
        const int compactSize = qRound(status.value("int8_mb").toDouble() * 100);
        const int scale = qMax(fullSize, compactSize);
        fp32Bar_->setRange(0, scale);
        int8Bar_->setRange(0, scale);
        fp32Bar_->setValue(fullSize);
        int8Bar_->setValue(compactSize);
        sizeChart_->show();
        setOutput(page, QFileInfo(fp32).absolutePath());
    } else {
        reviewFile_ = status.value("review_file").toString();
        reviewButton_->setVisible(QFileInfo(reviewFile_).isFile());
        savedThreshold_ = status.value("confidence").toDouble(confidence_->value());
        inferenceResults_ = status.value("results").toArray();
        if (!hasCandidates_ && !inferenceResults_.isEmpty())
            previewBoxes_ = inferenceResults_.first().toObject().value("boxes").toArray();
        inferTable_->setColumnHidden(2, false);
        for (const auto &item : inferenceResults_) {
            const auto result = item.toObject();
            addRow(inferTable_, {result.value("model").toString(), formatMetric(result, "size_mb", 2),
                   formatMetric(result, "avg_ms", 1), formatMetric(result, "fps", 1),
                   formatMetric(result, "map50"), formatMetric(result, "map50_95"),
                   QString::number(result.value("dets").toInt())});
        }
        const bool singleImage = mode_->currentIndex() == 0;
        for (int column : {3, 4, 5}) inferTable_->setColumnHidden(column, singleImage);
        inferTable_->setFixedHeight(singleImage ? 61 : 88);
        inferTable_->show();
        inferTable_->setCurrentCell(0, 0);
        updatePreview(0);
        if (!singleImage) page.status->setText(QStringLiteral("对比完成  ·  选择模型行或打开逐图复核"));
        setOutput(page, status.value("run_dir").toString());
    }
    if (!success) {
        // Normally Python already committed its final state. This settles a forced process exit.
        settler_->start(root_ + "/py_scripts/history_script.py",
                        {"settle", "--db", database_, "--key", recordKey_,
                         "--state", state == "stopped" ? "stopped" : "failed",
                         "--error=" + status.value("error").toString()}, root_);
        return;
    }
    if (history_->isVisible()) history_->refresh();
    if (closing_) close();
}

void MainWindow::closeEvent(QCloseEvent *event) {
    if (monitor_->busy()) {
        event->ignore();
        connect(monitor_, &PyRunner::finished, this, [this]{close();},Qt::SingleShotConnection);
        monitor_->stop();
        return;
    }
    if (!closing_ && !annotation_->confirmLeave()) {
        event->ignore();
        return;
    }
    if (settler_->busy()) {
        closing_ = true;
        event->ignore();
        return;
    }
    if (!active_) {
        event->accept();
        return;
    }
    event->ignore();
    if (closing_) return;
    if (QMessageBox::question(this, QStringLiteral("任务运行中"),
                              QStringLiteral("停止当前任务并退出软件？"),
                              QMessageBox::Yes | QMessageBox::No, QMessageBox::No) == QMessageBox::Yes) {
        if (!active_) {
            close();
            return;
        }
        closing_ = true;
        active_->stop->setEnabled(false);
        active_->status->setText(QStringLiteral("正在停止任务并退出…"));
        runner_->stop();
    }
}
