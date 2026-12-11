#pragma once

#include <QWidget>

class AnnotationCanvas;
class QLabel;
class QListWidget;
class QPushButton;

class AnnotationPage : public QWidget {
    Q_OBJECT
public:
    AnnotationPage(const QString &dataset, const QString &database, const QString &schema, QWidget *parent = nullptr);
    bool confirmLeave();

signals:
    void notice(const QString &message);

private:
    void openDirectory();
    void importImages();
    void loadDirectory(const QString &path);
    void selectImage(int row);
    bool save();
    QString labelPath() const;
    bool recordSave();
    void updateState();
    void message(const QString &text);

    QString root_, database_, schema_, suggested_;
    QStringList files_;
    int row_ = -1;
    bool dirty_ = false, valid_ = false;
    AnnotationCanvas *canvas_;
    QLabel *directory_, *imageInfo_, *feedback_;
    QListWidget *list_;
    QPushButton *save_, *remove_, *undo_, *previous_, *next_;
};
