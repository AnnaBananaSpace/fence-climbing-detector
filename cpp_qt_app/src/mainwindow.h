#pragma once

#include <QJsonArray>
#include <QMainWindow>
#include <QVector>
#include "pyrunner.h"

class QCloseEvent;
class QComboBox;
class QDoubleSpinBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QStackedWidget;
class QTableWidget;
class QVBoxLayout;
class Plot;
class Preview;
class HistoryPage;
class AnnotationPage;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(const QString &root);

protected:
    void closeEvent(QCloseEvent *event) override;

private:
    struct TaskPage {
        QWidget *page = nullptr;
        QVBoxLayout *body = nullptr;
        QWidget *settings = nullptr;
        QLabel *status = nullptr;
        QProgressBar *progress = nullptr;
        QPlainTextEdit *log = nullptr;
        QPushButton *start = nullptr;
        QPushButton *stop = nullptr;
        QPushButton *open = nullptr;
        QString output;
    };

    TaskPage makePage(const QString &title, const QString &description, const QString &action);
    QWidget *makeTrain();
    QWidget *makeQuant();
    QWidget *makeInfer();
    void bind(TaskPage &page);
    void start(TaskPage &page, const QString &script, const QStringList &args);
    void setOutput(TaskPage &page, const QString &path);
    void failInput(TaskPage &page, const QString &error);
    void updatePreview(int row);
    void clearDetection();
    void filterPreview();
    void finish(const QJsonObject &status);

    QString root_;
    QString defaultDataset_, database_, recordKey_;
    AnnotationPage *annotation_ = nullptr;
    HistoryPage *history_ = nullptr;
    PyRunner *monitor_ = nullptr;
    PyRunner *settler_ = nullptr;
    PyRunner *runner_ = nullptr;
    TaskPage *active_ = nullptr;
    TaskPage train_, quant_, infer_;
    QStackedWidget *stack_ = nullptr;
    QLabel *activity_ = nullptr;
    QLineEdit *dataset_ = nullptr, *weights_ = nullptr;
    QLineEdit *quantModel_ = nullptr, *modelA_ = nullptr, *modelB_ = nullptr, *source_ = nullptr;
    QLineEdit *evalDataset_ = nullptr, *evalConfig_ = nullptr;
    QComboBox *mode_ = nullptr;
    QLabel *sourceLabel_ = nullptr;
    QWidget *comparisonFields_ = nullptr;
    QTableWidget *trainTable_ = nullptr, *inferTable_ = nullptr;
    Plot *plot_ = nullptr;
    Preview *preview_ = nullptr;
    QLabel *previewTitle_ = nullptr;
    QLabel *quantResult_ = nullptr;
    QWidget *sizeChart_ = nullptr;
    QProgressBar *fp32Bar_ = nullptr, *int8Bar_ = nullptr;
    QJsonArray inferenceResults_;
    QJsonArray previewBoxes_;
    QDoubleSpinBox *confidence_ = nullptr;
    QLabel *scoreHint_ = nullptr;
    QPushButton *reviewButton_ = nullptr;
    QString reviewFile_;
    QPushButton *useExport_ = nullptr;
    QString exportFp32_, exportInt8_;
    double savedThreshold_ = 0;
    bool hasCandidates_ = false;
    bool closing_ = false;
};
