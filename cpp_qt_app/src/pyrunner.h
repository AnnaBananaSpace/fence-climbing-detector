#pragma once

#include <QJsonObject>
#include <QObject>
#include <QProcess>

class PyRunner : public QObject {
    Q_OBJECT
public:
    explicit PyRunner(QObject *parent = nullptr);
    ~PyRunner() override;
    void start(const QString &script, const QStringList &args, const QString &workDir);
    void stop();
    bool busy() const { return process_ != nullptr; }

signals:
    void logLine(const QString &text);
    void progress(int current, int total);
    void stage(const QJsonObject &data);
    void metrics(const QJsonObject &data);
    void finished(const QJsonObject &status);

private:
    void readOutput(bool flush = false);
    void readError(bool flush = false);
    void finish(int code, const QString &error = {});
    QProcess *process_ = nullptr;
    QByteArray output_, errors_;
    QJsonObject status_;
    QString stopFile_;
    bool stopping_ = false;
};
