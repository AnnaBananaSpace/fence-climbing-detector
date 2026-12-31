#include <QtWidgets>
#include <QtSql>
#include "pyrunner.h"

namespace {
class Screen:public QWidget {
    QPointF start;
    QRect area() const {
        auto s=image.size().scaled(size(),Qt::KeepAspectRatio);
        return QRect((width()-s.width())/2,(height()-s.height())/2,s.width(),s.height());
    }
    QPointF unit(QPointF p) const{
        auto r=area();
        return {qBound(0.,(p.x()-r.x())/r.width(),1.),qBound(0.,(p.y()-r.y())/r.height(),1.)};
    }
public:
    QImage image;
    bool locked=false;
    QRectF zone{0,0,1,1};
    QString region() const {
        return QString("%1,%2,%3,%4").arg(zone.left()).arg(zone.top()).arg(zone.right()).arg(zone.bottom());
    }
    void mousePressEvent(QMouseEvent *e) override{
        if(!locked&&!image.isNull()) start=unit(e->position());
    }
    void mouseMoveEvent(QMouseEvent *e) override{
        if(locked||image.isNull())return;
        auto z=QRectF(start,unit(e->position())).normalized();
        if(z.width()>.01&&z.height()>.01){zone=z;update();}
    }
    void paintEvent(QPaintEvent*) override{
        QPainter p(this);
        p.fillRect(rect(),QColor("#08131f"));
        p.setRenderHint(QPainter::SmoothPixmapTransform);
        if(image.isNull()){
            p.setPen(QColor("#213d52"));
            for(int x=0;x<width();x+=36)p.drawLine(x,0,x,height());
            for(int y=0;y<height();y+=36)p.drawLine(0,y,width(),y);
            p.setPen(QPen(QColor("#48ddcb"),3));
            p.drawRoundedRect(QRect(width()/2-32,height()/2-63,64,44),9,9);
            p.drawEllipse(QPoint(width()/2,height()/2-41),12,12);
            p.setPen(QColor("#bcd6e7"));
            p.drawText(rect().translated(0,19),Qt::AlignCenter,"选择来源后点击「预览画面」，拖动鼠标划定警戒区");
            return;
        }
        auto r=area();p.drawImage(r,image);
        if(zone.width()<1||zone.height()<1){
            QRectF box(r.x()+zone.x()*r.width(),r.y()+zone.y()*r.height(),zone.width()*r.width(),zone.height()*r.height());
            p.setClipRegion(QRegion(r).subtracted(QRegion(box.toRect())));
            p.fillRect(r,QColor(2,8,17,115));p.setClipping(false);
            p.setPen(QPen(QColor("#56f3db"),2));p.drawRect(box);
        }
    }
};
QLabel *title(QString t,bool big=false){
    auto l=new QLabel(t);l->setTextFormat(Qt::PlainText);
    l->setObjectName(big?"heading":"muted");return l;
}
QPushButton *btn(QString t,bool main=false){
    auto b=new QPushButton(t);b->setProperty("primary",main);b->setCursor(Qt::PointingHandCursor);return b;
}
QTableWidget *grid(){
    auto t=new QTableWidget;t->setEditTriggers(QAbstractItemView::NoEditTriggers);
    t->setSelectionBehavior(QAbstractItemView::SelectRows);t->setSelectionMode(QAbstractItemView::SingleSelection);
    t->verticalHeader()->hide();t->verticalHeader()->setDefaultSectionSize(36);
    t->setShowGrid(false);t->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    return t;
}
void row(QTableWidget*t,QStringList fields){
    auto i=t->rowCount();t->insertRow(i);int j=0;
    for(auto s:fields){auto c=new QTableWidgetItem(s);c->setToolTip(s);t->setItem(i,j++,c);}
}
class Center:public QWidget{
    QString root,dbPath,folder;
    QSqlDatabase db;
    PyRunner *worker=new PyRunner(this);
    Screen *screen=new Screen;
    QComboBox *mode=new QComboBox,*model=new QComboBox,*kind=new QComboBox;
    QLineEdit *source=new QLineEdit,*search=new QLineEdit;
    QDoubleSpinBox *conf=new QDoubleSpinBox;
    QLabel *status=title("准备就绪"),*score=title(""),*hint=title("");
    QTableWidget *table=grid();
    QPushButton *go=btn("开始检测",true),*test=btn("预览画面"),*stop=btn("停止"),*browse=btn("浏览"),*clear=btn("全画面");
    QStackedWidget *stack;
    bool preview=false;
    QStringList ids,paths;
    QList<QLabel*> stats;
    QSettings settings{"CampusLab","ClimbTrainer3"};
    QStringList models(){
        QStringList list;
        QDirIterator files(root+"/models",{"*.onnx"},QDir::Files,QDirIterator::Subdirectories);
        while(files.hasNext())list<<files.next();
        list.sort();
        const QStringList priority={"robust/climb_augmented.onnx","quant/course-pair/climb_course_int8.onnx","quant/course-pair/climb_course.onnx"};
        for(auto relative:priority){
            auto path=root+"/models/"+relative;
            if(list.removeAll(path))list.prepend(path);
        }
        list.append(settings.value("extra").toStringList());list.removeDuplicates();return list;
    }
    void refill(){
        auto prev=model->currentData().toString();
        model->clear();
        for(auto path:models()){
            auto name=QFileInfo(path).fileName();
            if(path==root+"/models/quant/course-pair/climb_course.onnx")name="课程模型   /   FP32";
            else if(path==root+"/models/robust/climb_augmented.onnx")name="增强模型   /   FP32";
            else if(path==root+"/models/quant/course-pair/climb_course_int8.onnx")name="轻量模型   /   INT8";
            model->addItem(name,path);
            model->setItemData(model->count()-1,path,Qt::ToolTipRole);
        }
        int i=model->findData(prev);
        if(i>=0)model->setCurrentIndex(i);else {int base=model->findText("课程模型   /   FP32");if(base>=0)model->setCurrentIndex(base);}
    }
    void lock(bool yes){
        for(QWidget *w:QList<QWidget*>{mode,model,source,conf,go,test,browse,clear})w->setEnabled(!yes);
        stop->setEnabled(yes);screen->locked=yes;
    }
    void run(bool first){
        if(worker->busy())return;
        if(source->text().trimmed().isEmpty()){status->setText("请先选择来源");return;}
        preview=first;
        if(first)screen->image={};
        status->setStyleSheet("color:#abc5de");
        lock(true);status->setText(first?"正在读取画面…":"正在载入模型…");
        QStringList args{"--mode",QStringList{"batch","video","camera"}.at(mode->currentIndex()),"--source",source->text(),
            "--model",model->currentData().toString(),"--db",dbPath,"--out",root+"/work/monitor",
            "--conf",QString::number(conf->value()),"--roi",screen->region()};
        if(first)args<<"--preview";
        worker->start(root+"/py_scripts/watch.py",args,root);
    }
    void homeStats(){
        int i=0;
        for(QString sql:QStringList{"SELECT coalesce(sum(frames),0) FROM watch_runs","SELECT count(*) FROM watch_alerts",
            "SELECT count(*) FROM jobs WHERE kind='training' AND status='success'",
            "SELECT count(*) FROM jobs WHERE kind='inference' AND status='success'"}){
            QSqlQuery q(db);stats[i++]->setText(q.exec(sql)&&q.next()?q.value(0).toString():"0");
        }
        QSqlQuery q(db);
        if(q.exec("SELECT started,frames,state FROM watch_runs ORDER BY id DESC LIMIT 1")&&q.next())
            hint->setText("最近监测   "+q.value(0).toString()+"    ·    "+q.value(1).toString()+" 帧");
        else hint->setText("打开智能监测，使用内置示例体验批量检测");
    }
    void refresh(){
        table->setRowCount(0);ids.clear();paths.clear();
        int k=kind->currentIndex();
        QStringList labels=k==0?QStringList{"开始时间","类型","来源","模型","阈值","帧数","命中帧","FPS","状态"}:
          k==1?QStringList{"预警时间","来源","模型","帧号","置信度","截图"}:
          QStringList{"模型文件","体积 MiB","原图 F1","模糊 F1","原图 ms","位置"};
        table->setColumnCount(labels.size());table->setHorizontalHeaderLabels(labels);
        auto add=[&](QString id,QString path,QStringList vals){
            if(!vals.join(" ").contains(search->text(),Qt::CaseInsensitive))return;
            ids<<id;paths<<path;row(table,vals);
        };
        if(k==2){
            QFile metrics(root+"/docs/watch_metrics.json");if(!metrics.open(QIODevice::ReadOnly))qWarning("No saved benchmark");
            auto data=QJsonDocument::fromJson(metrics.readAll()).object();
            for(auto path:models()){
                QFileInfo info(path);
                QString key=QDir(root+"/models").relativeFilePath(path);key.chop(5);
                auto d=data[key].toObject();
                auto val=[&](QString section,QString field){return d.isEmpty()?QString("—"):QString::number(d[section].toObject()[field].toDouble());};
                add(path,path,{info.fileName(),info.exists()?QString::number(info.size()/1048576.,'f',2):"已移动",val("original","f1"),val("blur","f1"),val("original","ms"),path});
            }
        }else{
            QSqlQuery q(db);
            if(!q.exec(k==0?"SELECT id,folder,started,mode,source,model,threshold,frames,hits,round(fps,1),state FROM watch_runs ORDER BY id DESC":
             "SELECT a.id,a.image,a.stamp,r.source,r.model,a.frame,round(a.score,3),a.image FROM watch_alerts a JOIN watch_runs r ON r.id=a.run_id ORDER BY a.id DESC"))return;
            const QMap<QString,QString> translate={{"video","视频"},{"camera","摄像头"},{"batch","图片批量"},{"success","完成"},{"failed","失败"},{"stopped","停止"},{"running","运行中"}};
            while(q.next()){
                QStringList values;
                for(int i=2;i<labels.size()+2;i++){
                    QString t=q.value(i).toString();
                    if((k==0&&i==5)||(k==1&&i==4))t=QFileInfo(t).fileName();
                    values<<translate.value(t,t);
                }
                add(q.value(0).toString(),q.value(1).toString(),values);
            }
        }
    }
    void openRow(){
        int i=table->currentRow();if(i<0)return;
        QString path=paths[i];
        if(kind->currentIndex()==2){
            if(worker->busy())return;
            refill();model->setCurrentIndex(model->findData(path));stack->setCurrentIndex(6);return;
        }
        if(QFileInfo(path).exists())QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
    void removeRow(){
        int i=table->currentRow(),k=kind->currentIndex();if(i<0)return;
        if(worker->busy()){QMessageBox::information(this,"提示","请先停止监测");return;}
        if(k==2&&!settings.value("extra").toStringList().contains(ids[i])){
            QMessageBox::information(this,"模型管理","项目目录内的模型自动列出，不能在这里移除。");return;
        }
        if(QMessageBox::question(this,"确认移除",k==2?"移除此模型引用？不会删除文件。":k==0?"删除选中记录及关联预警？保留输出文件。":"删除选中预警记录？保留截图文件。")!=QMessageBox::Yes)return;
        if(k==2){auto l=settings.value("extra").toStringList();l.removeAll(ids[i]);settings.setValue("extra",l);refill();}
        else{
            QSqlQuery q(db);q.prepare(k==0?"DELETE FROM watch_runs WHERE id=?":"DELETE FROM watch_alerts WHERE id=?");
            q.addBindValue(ids[i]);if(!q.exec())QMessageBox::warning(this,"删除失败",q.lastError().text());
        }
        refresh();homeStats();
    }
    void exportRows(){
        auto path=QFileDialog::getSaveFileName(this,"导出当前结果","监测清单.csv","CSV (*.csv)");
        if(path.isEmpty())return;
        QSaveFile file(path);if(!file.open(QIODevice::WriteOnly))return;
        file.write("\xef\xbb\xbf");
        for(int i=-1;i<table->rowCount();i++){
            QStringList line;
            for(int j=0;j<table->columnCount();j++){
                QString v=(i<0?table->horizontalHeaderItem(j):table->item(i,j))->text();
                if(v.trimmed().contains(QRegularExpression("^[=+@-]")))v.prepend("'");
                line<<("\""+v.replace("\"","\"\"")+"\"");
            }
            file.write((line.join(",")+"\r\n").toUtf8());
        }
        if(!file.commit())QMessageBox::warning(this,"导出失败",file.errorString());
    }
public:
    Center(QString r,QString database,QStackedWidget *s):root(QDir::fromNativeSeparators(r)),dbPath(database),stack(s){
        QDir().mkpath(QFileInfo(database).absolutePath());
        db=QSqlDatabase::addDatabase("QSQLITE","monitor");
        db.setDatabaseName(database);db.open();
        QSqlQuery q(db);q.exec("PRAGMA foreign_keys=ON");q.exec("PRAGMA busy_timeout=4000");
        QFile ddl(root+"/db/watch.sql");if(!ddl.open(QIODevice::ReadOnly))status->setText("缺少 db/watch.sql");
        for(auto cmd:QString::fromUtf8(ddl.readAll()).split(';'))if(!cmd.trimmed().isEmpty())q.exec(cmd);
        auto layout=new QVBoxLayout(this);layout->setContentsMargins(24,18,24,20);layout->setSpacing(12);
        layout->addWidget(title("智能监测",true));
        layout->addWidget(title("框中心进入警戒区时计入检测。视频连续命中 3 帧触发一次预警，连续 3 帧无目标后重新计数。"));
        auto line=new QHBoxLayout;
        mode->addItems({"批量图片","本地视频","摄像头"});
        source->setText(root+"/datasets/course-demo/train/images");
        line->addWidget(mode);line->addWidget(source,1);line->addWidget(browse);line->addWidget(test);
        layout->addLayout(line);
        auto opts=new QHBoxLayout;
        conf->setRange(.01,.99);conf->setSingleStep(.05);conf->setValue(.4);
        refill();
        opts->addWidget(title("检测模型"));opts->addWidget(model,1);opts->addWidget(title("置信度"));opts->addWidget(conf);opts->addWidget(clear);
        auto save=btn("保存当前帧");opts->addWidget(save);layout->addLayout(opts);
        screen->setMinimumSize(320,190);screen->setCursor(Qt::CrossCursor);layout->addWidget(screen,1);
        score->setWordWrap(true);score->setStyleSheet("color:#76efda; font-size:16px;font-weight:600;");
        status->setWordWrap(true);layout->addWidget(score);layout->addWidget(status);
        auto actions=new QHBoxLayout;auto files=btn("打开输出");auto records=btn("查看记录");
        for(auto b:{go,stop,files,records})actions->addWidget(b);
        layout->addLayout(actions);lock(false);
        connect(source,&QLineEdit::textChanged,this,[this]{screen->zone={0,0,1,1};screen->image={};screen->update();score->clear();});
        connect(mode,&QComboBox::currentIndexChanged,this,[this](int i){
            source->setText(i==2?"0":i==1?root+"/datasets/monitor-demo.avi":root+"/datasets/course-demo/train/images");
            source->setPlaceholderText(i==2?"设备编号":"选择本地文件");
            status->setText(i==2?"填写摄像头编号。仅在预览或开始后采集，停止后释放设备。":"准备就绪");
        });
        connect(browse,&QPushButton::clicked,this,[this]{
            if(mode->currentIndex()==2){source->selectAll();source->setFocus();return;}
            auto p=mode->currentIndex()?QFileDialog::getOpenFileName(this,"选择视频",{},"视频 (*.mp4 *.avi *.mkv *.mov *.webm)"):QFileDialog::getExistingDirectory(this,"选择图片目录");
            if(!p.isEmpty())source->setText(p);
        });
        connect(test,&QPushButton::clicked,this,[this]{run(true);});
        connect(go,&QPushButton::clicked,this,[this]{run(false);});
        connect(stop,&QPushButton::clicked,worker,&PyRunner::stop);
        connect(clear,&QPushButton::clicked,this,[this]{screen->zone={0,0,1,1};screen->update();});
        connect(files,&QPushButton::clicked,this,[this]{QDesktopServices::openUrl(QUrl::fromLocalFile(folder.isEmpty()?root+"/work":folder));});
        connect(records,&QPushButton::clicked,this,[this]{stack->setCurrentIndex(7);});
        connect(save,&QPushButton::clicked,this,[this]{
            if(screen->image.isNull())return;
            QString p=QFileDialog::getSaveFileName(this,"保存当前帧","监测截图.png","PNG (*.png)");
            if(!p.isEmpty()&&!screen->image.save(p))status->setText("截图保存失败");
        });
        connect(worker,&PyRunner::stage,this,[this](QJsonObject data){
            screen->image=QImage::fromData(QByteArray::fromBase64(data["picture"].toString().toLatin1()));screen->update();
            score->setText(data["message"].toString());
            if(data.contains("folder"))folder=data["folder"].toString();
            if(data["alarm"].toBool()){
                QApplication::alert(window(),2500);
                status->setText("●  疑似翻越   /   已保存预警截图   "+QTime::currentTime().toString());
                status->setStyleSheet("color:#ffad88;font-weight:700;");
            }
        });
        connect(worker,&PyRunner::finished,this,[this](QJsonObject result){
            lock(false);
            QString st=result["state"].toString();
            status->setStyleSheet(st=="failed"?"color:#ffa994":"color:#abc5de");
            status->setText(st=="failed"?result["error"].toString():st=="stopped"?"已停止":preview?"预览完成":"检测完成   ·   可在记录中查看预警与导出结果");
            homeStats();
        });
        connect(go,&QPushButton::clicked,this,[this]{score->clear();});
        s->addWidget(this);
        auto archive=new QWidget;auto panel=new QVBoxLayout(archive);panel->setContentsMargins(24,20,24,20);panel->setSpacing(14);
        panel->addWidget(title("记录与模型",true));
        panel->addWidget(title("双击记录打开输出目录，双击预警查看截图，双击模型切换至智能监测。模型指标为随包离线实验结果。"));
        auto bar=new QHBoxLayout;kind->addItems({"监测任务","预警截图","模型管理"});
        search->setPlaceholderText("按日期、文件、状态或模型筛选");search->setClearButtonEnabled(true);
        auto reload=btn("刷新");auto add=btn("添加模型");auto exp=btn("导出 CSV",true);
        bar->addWidget(kind);bar->addWidget(search,1);bar->addWidget(reload);bar->addWidget(add);bar->addWidget(exp);panel->addLayout(bar);panel->addWidget(table);
        auto bottom=new QHBoxLayout;auto open=btn("打开所选",true);auto del=btn("移除记录");
        bottom->addWidget(open);bottom->addWidget(del);bottom->addStretch();bottom->addWidget(title("移除记录不会删除本地文件"));
        panel->addLayout(bottom);s->addWidget(archive);
        connect(open,&QPushButton::clicked,this,[this]{openRow();});
        connect(table,&QTableWidget::cellDoubleClicked,this,[this]{openRow();});
        connect(del,&QPushButton::clicked,this,[this]{removeRow();});
        connect(exp,&QPushButton::clicked,this,[this]{exportRows();});
        connect(reload,&QPushButton::clicked,this,[this]{refresh();});
        connect(search,&QLineEdit::textChanged,this,[this]{refresh();});
        connect(kind,&QComboBox::currentIndexChanged,this,[this,open](int i){search->clear();open->setText(i==2?"使用模型":"打开所选");refresh();});
        connect(add,&QPushButton::clicked,this,[this]{
            if(worker->busy())return;
            auto p=QFileDialog::getOpenFileName(this,"添加本地单类模型",{},"ONNX (*.onnx)");
            if(p.isEmpty())return;
            if(!models().contains(p)){auto l=settings.value("extra").toStringList();l<<p;settings.setValue("extra",l);}
            kind->setCurrentIndex(2);search->clear();refill();refresh();
        });
        auto home=qobject_cast<QVBoxLayout*>(s->widget(0)->layout());
        auto cards=new QHBoxLayout;
        int i=0;
        for(QString text:QStringList{"监测帧数","预警记录","训练完成","评估完成"}){
            auto tile=new QFrame;auto box=new QHBoxLayout(tile);
            auto value=title("0");stats<<value;
            QString color=QStringList{"#5ef1d7","#ffb392","#a5baff","#e0b0ff"}[i++];
            tile->setObjectName("stat");tile->setStyleSheet("QFrame#stat{border:1px solid #2b465d;border-radius:12px;background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #18364b,stop:1 #142035);}");
            value->setStyleSheet("font-weight:700;font-size:21px;color:"+color);
            box->addWidget(title(text));box->addWidget(value);cards->addWidget(tile);
        }
        home->insertLayout(1,cards);
        QFile bench(root+"/docs/watch_metrics.json");
        if(bench.open(QIODevice::ReadOnly)){
            auto record=QJsonDocument::fromJson(bench.readAll()).object()["quant/course-pair/climb_course"].toObject()["original"].toObject();
            auto f1=title("课程模型   /   原图 F1    "+QString::number(record["f1"].toDouble(),'f',3));
            f1->setStyleSheet("color:#94dacb;font-weight:600;");
            cards->addWidget(f1);
        }
        auto jump=new QHBoxLayout;auto watch=btn("进入智能监测",true);auto log=btn("记录与模型");
        jump->addWidget(hint,1);jump->addWidget(watch);jump->addWidget(log);home->insertLayout(2,jump);
        connect(watch,&QPushButton::clicked,this,[this]{stack->setCurrentIndex(6);});
        connect(log,&QPushButton::clicked,this,[this]{stack->setCurrentIndex(7);});
        connect(s,&QStackedWidget::currentChanged,this,[this](int i){
            if(i==7)refresh();
            if(i!=6&&mode->currentIndex()==2&&worker->busy())worker->stop();
            if(i==6&&!worker->busy())refill();
            if(i==0)homeStats();
        });
        homeStats();
    }
};
}
PyRunner *installMonitor(QStackedWidget *stack,QString root,QString db){
    auto page=new Center(root,db,stack);
    return page->findChild<PyRunner*>();
}

