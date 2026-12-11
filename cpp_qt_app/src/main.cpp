#include <QApplication>
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include "mainwindow.h"

// 从 exe 目录向上查找包含 py_scripts 的项目根目录
static QString findProjectRoot() {
    QDir d(QCoreApplication::applicationDirPath());
    for (int i = 0; i < 5; ++i) {
        if (QFileInfo::exists(d.filePath("py_scripts/train_script.py"))) return d.absolutePath();
        if (!d.cdUp()) break;
    }
    return QDir::currentPath();
}

int main(int argc, char *argv[]) {
    QApplication app(argc, argv);
    MainWindow w(findProjectRoot());
    w.show();
    return app.exec();
}
