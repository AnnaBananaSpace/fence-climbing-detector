#include "history_page.h"
#include "pyrunner.h"

#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSignalBlocker>
#include <QTabWidget>
#include <QTableWidget>
#include <QUrl>
#include <QVBoxLayout>

namespace {
const QStringList keys{"datasets", "training", "inference", "quantization"};

QString value(const QJsonObject &data, const QString &key, const QString &fallback = QStringLiteral("—")) {
    const auto item = data.value(key);
    if (item.isDouble()) return QString::number(item.toDouble(), 'g', 5);
    return item.toString().isEmpty() ? fallback : item.toString();
}

QString statusName(const QString &key) {
    if (key == "success") return QStringLiteral("完成");
    if (key == "failed") return QStringLiteral("失败");
    if (key == "stopped") return QStringLiteral("已停止");
    if (key == "running") return QStringLiteral("运行中");
    return QStringLiteral("中断");
}

QString filename(const QJsonObject &item, const QString &key) {
    const auto path = item.value(key).toString();
    return path.isEmpty() ? QStringLiteral("—") : QFileInfo(path).fileName();
}

QString json(const QJsonObject &data) {
    return QString::fromUtf8(QJsonDocument(data).toJson(QJsonDocument::Indented));
}

QString people(const QJsonObject &item, const QString &key) {
    return value(item, key, QStringLiteral("未登记"));
}

QStringList classNames(const QJsonObject &stats) {
    QStringList result;
    for (const auto &category : stats.value("classes").toArray())
        result << category.toObject().value("name").toString();
    return result;
}
}

HistoryPage::HistoryPage(const QString &root, const QString &database, const QString &defaultDataset)
    : root_(root), database_(database), defaultDataset_(defaultDataset), runner_(new PyRunner(this)) {
    auto *layout = new QVBoxLayout(this);
    layout->setContentsMargins(23, 20, 23, 18);
    auto *title = new QLabel(QStringLiteral("业务数据"));
    title->setObjectName("heading");
    layout->addWidget(title);
    auto *intro = new QLabel(QStringLiteral("登记数据集与人员信息，查阅训练、量化和推理的历史记录。"));
    intro->setObjectName("muted");
    layout->addWidget(intro);
    auto *actions = new QHBoxLayout;
    edit_ = new QPushButton(QStringLiteral("登记 / 更新数据集"));
    edit_->setProperty("primary", true);
    actions->addWidget(edit_);
    refresh_ = new QPushButton(QStringLiteral("刷新"));
    actions->addWidget(refresh_);
    open_ = new QPushButton(QStringLiteral("打开结果目录"));
    open_->setEnabled(false);
    actions->addWidget(open_);
    status_ = new QLabel;
    status_->setWordWrap(true);
    actions->addWidget(status_, 1);
    layout->addLayout(actions);

    tabs_ = new QTabWidget;
    tabs_->setStyleSheet("QTabWidget::pane{border:1px solid #294153;}"
                        "QTabBar::tab{background:#172a3a;color:#a8bfd1;padding:8px 15px;}"
                        "QTabBar::tab:selected{background:#22444b;color:#6aefdb;}");
    const QStringList titles{QStringLiteral("数据集"), QStringLiteral("训练"),
                             QStringLiteral("推理"), QStringLiteral("量化")};
    const QList<QStringList> headers{
        {QStringLiteral("数据集"), QStringLiteral("上传者"), QStringLiteral("标注者"),
         QStringLiteral("图片"), QStringLiteral("类别"), QStringLiteral("目标框")},
        {QStringLiteral("开始时间"), QStringLiteral("状态"), QStringLiteral("模型"),
         QStringLiteral("已记录轮次"), QStringLiteral("mAP50")},
        {QStringLiteral("开始时间"), QStringLiteral("状态"), QStringLiteral("预览图片"), QStringLiteral("目标框合计")},
        {QStringLiteral("开始时间"), QStringLiteral("状态"), QStringLiteral("FP32 文件"), QStringLiteral("体积比")}
    };
    for (int index = 0; index < keys.size(); ++index) {
        auto *table = new QTableWidget(0, headers[index].size());
        table->setHorizontalHeaderLabels(headers[index]);
        table->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
        table->verticalHeader()->hide();
        table->setShowGrid(false);
        table->setSelectionBehavior(QAbstractItemView::SelectRows);
        table->setSelectionMode(QAbstractItemView::SingleSelection);
        table->setEditTriggers(QAbstractItemView::NoEditTriggers);
        tabs_->addTab(table, titles[index]);
        connect(table, &QTableWidget::currentCellChanged, this, [this] { selectionChanged(); });
    }
    layout->addWidget(tabs_, 3);
    detail_ = new QPlainTextEdit;
    detail_->setReadOnly(true);
    detail_->setPlaceholderText(QStringLiteral("选择一条记录查看详情。"));
    layout->addWidget(detail_, 2);
    connect(tabs_, &QTabWidget::currentChanged, this, [this] { selectionChanged(); });
    connect(edit_, &QPushButton::clicked, this, [this] { editDataset(); });
    connect(refresh_, &QPushButton::clicked, this, &HistoryPage::refresh);
    connect(open_, &QPushButton::clicked, this, [this] {
        QDesktopServices::openUrl(QUrl::fromLocalFile(artifact_));
    });
    connect(runner_, &PyRunner::finished, this, &HistoryPage::complete);
}

void HistoryPage::showEvent(QShowEvent *event) {
    QWidget::showEvent(event);
    refresh();
}

void HistoryPage::refresh() {
    if (!runner_->busy()) call("list");
}

void HistoryPage::call(const QString &action, const QStringList &arguments) {
    if (runner_->busy()) return;
    action_ = action;
    edit_->setEnabled(false);
    refresh_->setEnabled(false);
    status_->setText(action == "register" ? QStringLiteral("正在校验和登记…") : QStringLiteral("正在读取数据库…"));
    runner_->start(root_ + "/py_scripts/history_script.py", QStringList{action, "--db", database_} + arguments, root_);
}


void HistoryPage::complete(const QJsonObject &result) {
    edit_->setEnabled(true);
    refresh_->setEnabled(true);
    if (result.value("state").toString() != "success") {
        status_->setText(value(result, "error", QStringLiteral("数据库操作未完成。")));
        return;
    }
    if (action_ == "detail") {
        status_->clear();
        details(result.value("entry").toObject());
        return;
    }
    catalog_ = result;
    display(catalog_);
    status_->setText(action_ == "register" ? QStringLiteral("数据集已保存。") : QStringLiteral("每类最多显示最近 200 条"));
    if (action_ == "register") tabs_->setCurrentIndex(0);
}

void HistoryPage::display(const QJsonObject &catalog) {
    for (int index = 0; index < keys.size(); ++index) {
        auto *table = static_cast<QTableWidget *>(tabs_->widget(index));
        const QSignalBlocker blocked(table);
        table->setRowCount(0);
        for (const auto &entry : catalog.value(keys[index]).toArray()) {
            const auto row = entry.toObject();
            const auto stats = row.value("stats").toObject();
            const auto time = value(row, "started_at");
            const auto state = statusName(row.value("status").toString());
            QStringList columns;
            switch (index) {
            case 0: columns = {value(row,"name"), people(row,"uploader"), people(row,"annotators"),
                               value(stats,"images"), classNames(stats).join(", "), value(stats,"boxes")}; break;
            case 1: columns = {time,state,filename(row,"model"),value(row,"epochs"),value(row,"map50")}; break;
            case 2: columns = {time,state,filename(row,"image"),value(row,"dets")}; break;
            case 3: columns = {time,state,filename(row,"fp32"),value(row,"ratio")}; break;
            }
            const int line = table->rowCount();
            table->insertRow(line);
            for (int col = 0; col < columns.size(); ++col) {
                auto *cell = new QTableWidgetItem(columns[col]);
                cell->setToolTip(columns[col]);
                table->setItem(line,col,cell);
            }
        }
        if (index == 0 && table->rowCount()) table->setCurrentCell(0,0);
    }
    selectionChanged();
}

void HistoryPage::selectionChanged() {
    detail_->clear();
    artifact_.clear();
    open_->setEnabled(false);
    const int index = tabs_->currentIndex();
    const auto *table = static_cast<QTableWidget *>(tabs_->currentWidget());
    const auto entries = catalog_.value(keys.value(index)).toArray();
    const auto row = table->currentRow();
    if (row < 0 || row >= entries.size()) return;
    const auto record = entries.at(row).toObject();
    if (index == 0) {
        const auto stats = record.value("stats").toObject();
        QStringList lines{value(record,"name"), value(record,"path"),
            QStringLiteral("上传者：%1    标注者：%2").arg(people(record,"uploader"),people(record,"annotators")),
            QStringLiteral("图片 %1 张 · 有标注 %2 张 · 缺标注 %3 张 · 含目标 %4 张")
                .arg(value(stats,"images"), value(stats,"labeled_images"),
                     value(stats,"missing_labels"), value(stats,"positive_images"))};
        for (const auto &category : stats.value("classes").toArray()) {
            const auto item = category.toObject();
            lines << QStringLiteral("类别 %1：%2 个目标框").arg(value(item,"name"),value(item,"boxes"));
        }
        const auto splits = stats.value("splits").toObject();
        if (!splits.isEmpty())
            lines << QStringLiteral("原始划分  train %1 · val %2 · test %3")
                .arg(value(splits,"train","0"),value(splits,"val","0"),value(splits,"test","0"));
        detail_->setPlainText(lines.join('\n'));
        artifact_ = record.value("path").toString();
        open_->setEnabled(QFileInfo(artifact_).isDir());
    } else if (!runner_->busy()) {
        call("detail", {"--key", record.value("id").toString()});
    }
}

void HistoryPage::details(const QJsonObject &job) {
    const int index = tabs_->currentIndex();
    if (index <= 0) return;
    const auto *table = static_cast<QTableWidget *>(tabs_->currentWidget());
    const auto rows = catalog_.value(keys[index]).toArray();
    const int active = table->currentRow();
    if (active < 0 || active >= rows.size()) return;
    if (rows.at(active).toObject().value("id") != job.value("id")) {
        selectionChanged();
        return;
    }

    const auto result = job.value("result").toObject();
    QStringList lines{QStringLiteral("%1  ·  %2").arg(value(job,"started_at"), statusName(value(job,"status"))),
        QStringLiteral("记录编号  %1").arg(value(job,"id"))};
    if (!job.value("error").toString().isEmpty()) lines << value(job,"error");
    if (index == 1) {
        const auto metrics = result.value("metrics").toObject();
        lines << QStringLiteral("mAP50 %1 · mAP50–95 %2 · Precision %3 · Recall %4")
                 .arg(value(metrics,"map50"),value(metrics,"map50_95"),value(metrics,"precision"),value(metrics,"recall"));
        if (!result.value("metrics_source").toString().isEmpty()) lines << value(result,"metrics_source");
        lines << QStringLiteral("训练权重  %1").arg(value(result,"model_path"));
        for (const auto &dataset : job.value("datasets").toArray())
            lines << QStringLiteral("训练数据集  %1").arg(value(dataset.toObject(),"name"));
    } else if (index == 2) {
        for (const auto &item : result.value("results").toArray()) {
            const auto model = item.toObject();
            lines << QStringLiteral("%1 · 目标 %2 · 耗时 %3 ms · mAP50 %4")
                .arg(value(model,"model"),value(model,"dets"),value(model,"avg_ms"),value(model,"map50"));
        }
    } else {
        lines << QStringLiteral("FP32  %1 MiB · INT8  %2 MiB · 体积比  %3×")
                 .arg(value(result,"fp32_mb"),value(result,"int8_mb"),value(result,"ratio"));
    }
    lines << QStringLiteral("\n参数、指标与产物详情") << json(job);
    detail_->setPlainText(lines.join('\n'));
    artifact_ = result.value("run_dir").toString();
    if (artifact_.isEmpty()) {
        const auto file = result.value(index == 3 ? "fp32_path" : "model_path").toString();
        if (!file.isEmpty()) artifact_ = QFileInfo(file).absolutePath();
    }
    open_->setEnabled(QFileInfo(artifact_).isDir());
}

void HistoryPage::editDataset() {
    QJsonObject item;
    if (tabs_->currentIndex() == 0) {
        const auto *table = static_cast<QTableWidget *>(tabs_->currentWidget());
        const auto records = catalog_.value("datasets").toArray();
        if (table->currentRow() >= 0 && table->currentRow() < records.size())
            item = records.at(table->currentRow()).toObject();
    }
    QDialog dialog(this);
    dialog.setWindowTitle(QStringLiteral("登记数据集"));
    dialog.setMinimumWidth(550);
    auto *layout = new QFormLayout(&dialog);
    auto *row = new QWidget;
    auto *paths = new QHBoxLayout(row);
    paths->setContentsMargins(0,0,0,0);
    auto *path = new QLineEdit(QDir::toNativeSeparators(item.value("path").toString(defaultDataset_)));
    path->setCursorPosition(path->text().size());
    auto *choose = new QPushButton(QStringLiteral("浏览"));
    paths->addWidget(path,1);
    paths->addWidget(choose);
    layout->addRow(QStringLiteral("YOLO 数据集"),row);
    auto *uploader = new QLineEdit(item.value("uploader").toString());
    auto *annotators = new QLineEdit(item.value("annotators").toString());
    uploader->setMaxLength(120);
    annotators->setMaxLength(300);
    uploader->setPlaceholderText(QStringLiteral("未知可留空"));
    annotators->setPlaceholderText(QStringLiteral("多人可用顿号分隔"));
    layout->addRow(QStringLiteral("上传者"),uploader);
    layout->addRow(QStringLiteral("标注者"),annotators);
    auto *buttons = new QDialogButtonBox(QDialogButtonBox::Save | QDialogButtonBox::Cancel);
    buttons->button(QDialogButtonBox::Save)->setText(QStringLiteral("保存"));
    buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("取消"));
    layout->addRow(buttons);
    connect(path,&QLineEdit::textChanged,&dialog,[=] { uploader->clear(); annotators->clear(); });
    connect(choose,&QPushButton::clicked,&dialog,[&dialog,path] {
        const auto selected = QFileDialog::getExistingDirectory(&dialog,QStringLiteral("选择 YOLO 数据集"),path->text());
        if (!selected.isEmpty()) path->setText(QDir::toNativeSeparators(selected));
    });
    connect(buttons,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);
    connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
    if (dialog.exec() == QDialog::Accepted)
        call("register",{"--dataset",QDir::fromNativeSeparators(path->text().trimmed()),
                         "--uploader=" + uploader->text(), "--annotators=" + annotators->text()});
}

