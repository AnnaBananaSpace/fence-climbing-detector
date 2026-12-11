#pragma once

#include <QJsonObject>
#include <QWidget>

class QLabel;
class QPlainTextEdit;
class QPushButton;
class QTabWidget;
class QTableWidget;
class PyRunner;

class HistoryPage : public QWidget {
public:
    HistoryPage(const QString &root, const QString &database, const QString &defaultDataset);
    void refresh();

protected:
    void showEvent(QShowEvent *event) override;

private:
    void call(const QString &action, const QStringList &arguments = {});
    void complete(const QJsonObject &status);
    void display(const QJsonObject &catalog);
    void selectionChanged();
    void editDataset();
    void details(const QJsonObject &record);

    QString root_, database_, defaultDataset_, action_, artifact_;
    QJsonObject catalog_;
    PyRunner *runner_;
    QLabel *status_;
    QPushButton *edit_, *refresh_, *open_;
    QTabWidget *tabs_;
    QPlainTextEdit *detail_;
};
