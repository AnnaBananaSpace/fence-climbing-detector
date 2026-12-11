#include "pyrunner.h"

#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QTimer>
#include <QUuid>

PyRunner::PyRunner(QObject *parent) : QObject(parent) {}

PyRunner::~PyRunner() {
    if (process_) {
        disconnect(process_, nullptr, this, nullptr);
        process_->kill();
        process_->waitForFinished(2000);
    }
    if (!stopFile_.isEmpty()) QFile::remove(stopFile_);
}

void PyRunner::start(const QString &script, const QStringList &args, const QString &workDir) {
    if (busy()) return;
    process_ = new QProcess(this);
    status_ = {};
    output_.clear();
    errors_.clear();
    stopping_ = false;
    stopFile_ = QDir(QDir::tempPath()).filePath(
        "climbtrainer-" + QUuid::createUuid().toString(QUuid::WithoutBraces) + ".stop");

    auto env = QProcessEnvironment::systemEnvironment();
    env.insert("PYTHONUTF8", "1");
    env.insert("PYTHONUNBUFFERED", "1");
    env.insert("YOLO_AUTOINSTALL", "false");
    process_->setProcessEnvironment(env);
    process_->setWorkingDirectory(workDir);
    connect(process_, &QProcess::readyReadStandardOutput, this, [this] { readOutput(); });
    connect(process_, &QProcess::readyReadStandardError, this, [this] { readError(); });
    connect(process_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart)
            finish(-1, QStringLiteral("Python 无法启动。请检查 PATH 或 CLIMBTRAINER_PYTHON。%1")
                           .arg(process_->errorString()));
    });
    connect(process_, &QProcess::finished, this, [this](int code, QProcess::ExitStatus exit) {
        if (exit == QProcess::CrashExit && !stopping_) {
            finish(-1, QStringLiteral("Python 进程异常退出，请查看日志。"));
        } else {
            finish(code);
        }
    });

    QString python = env.value("CLIMBTRAINER_PYTHON");
    if (python.isEmpty()) python = QStandardPaths::findExecutable("python");
    if (python.isEmpty()) python = "python";
    process_->start(python, QStringList{script} + args + QStringList{"--stop-file", stopFile_});
}

void PyRunner::stop() {
    if (!process_ || stopping_) return;
    stopping_ = true;
    QFile file(stopFile_);
    if (file.open(QIODevice::WriteOnly)) {
        file.write("stop");
        file.close();
        emit logLine(QStringLiteral("已请求停止，正在等待当前步骤结束。"));
    } else {
        emit logLine(QStringLiteral("无法写入停止标记，将结束后台进程。"));
        process_->kill();
        return;
    }
    auto *task = process_;
    QTimer::singleShot(20000, task, [this, task] {
        if (process_ == task && task->state() != QProcess::NotRunning) {
            emit logLine(QStringLiteral("等待超时，已结束后台进程。"));
            task->kill();
        }
    });
}

static QString takeLine(QByteArray &buffer, qsizetype end) {
    static const QRegularExpression terminalControl(QStringLiteral("\\x1b\\[[0-?]*[ -/]*[@-~]"));
    auto line = QString::fromUtf8(buffer.first(end));
    line.remove(terminalControl);
    buffer.remove(0, end + 1);
    return line.trimmed();
}

void PyRunner::readOutput(bool flush) {
    output_ += process_->readAllStandardOutput().replace('\r', '\n');
    if (flush) output_ += '\n';
    while (const auto end = output_.indexOf('\n') + 1) {
        const auto line = takeLine(output_, end - 1);
        if (line.isEmpty()) continue;
        if (!line.startsWith("@@")) {
            emit logLine(line);
            continue;
        }
        const auto data = QJsonDocument::fromJson(line.sliced(2).toUtf8()).object();
        const auto type = data.value("type").toString();
        if (type == "progress")
            emit progress(data.value("epoch").toInt(), data.value("total").toInt());
        else if (type == "stage")
            emit stage(data);
        else if (type == "metrics")
            emit metrics(data);
        else if (type == "status") {
            status_ = data;
            if (data.value("state").toString() == "running")
                emit stage({{"message", QStringLiteral("后台已启动，正在准备任务…")}});
        }
        else
            emit logLine(line);
    }
}

void PyRunner::readError(bool flush) {
    errors_ += process_->readAllStandardError().replace('\r', '\n');
    if (flush) errors_ += '\n';
    while (const auto end = errors_.indexOf('\n') + 1) {
        const auto line = takeLine(errors_, end - 1);
        if (!line.isEmpty()) emit logLine(line);
    }
}

void PyRunner::finish(int code, const QString &error) {
    readOutput(true);
    readError(true);
    process_->deleteLater();
    process_ = nullptr;
    QFile::remove(stopFile_);
    stopFile_.clear();
    const auto state = status_.value("state").toString();
    if (code == 2 || (stopping_ && state != "success" && state != "failed")) {
        status_ = {{"state", "stopped"}};
    } else if ((code != 0 && state != "failed") || (code == 0 && state != "success")) {
        status_ = {{"state", "failed"}, {"error", error.isEmpty()
            ? QStringLiteral("后台未返回有效结果（退出码 %1），请查看日志。").arg(code) : error}};
    }
    emit finished(status_);
}
