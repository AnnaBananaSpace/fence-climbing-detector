PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    uploader TEXT NOT NULL DEFAULT '',
    annotators TEXT NOT NULL DEFAULT '',
    stats TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK(kind IN ('training', 'inference', 'quantization')),
    status TEXT NOT NULL CHECK(status IN ('running', 'success', 'failed', 'stopped', 'interrupted')),
    params TEXT NOT NULL,
    result TEXT,
    error TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS jobs_history ON jobs(kind, started_at DESC);
CREATE TABLE IF NOT EXISTS job_datasets (
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    stats_snapshot TEXT NOT NULL,
    PRIMARY KEY(job_id, dataset_id)
);
CREATE TABLE IF NOT EXISTS training_epochs (
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    epoch INTEGER NOT NULL,
    metrics TEXT NOT NULL,
    PRIMARY KEY(job_id, epoch)
);
CREATE TABLE IF NOT EXISTS model_artifacts (
    id INTEGER PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    format TEXT NOT NULL,
    metrics TEXT NOT NULL,
    UNIQUE(job_id, path)
);
CREATE UNIQUE INDEX IF NOT EXISTS artifact_job_format ON model_artifacts(job_id,format);
CREATE TABLE IF NOT EXISTS inference_results (
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    result_no INTEGER NOT NULL,
    model TEXT NOT NULL,
    preview_path TEXT,
    detection_count INTEGER,
    metrics TEXT NOT NULL,
    detections TEXT,
    PRIMARY KEY(job_id, result_no)
);
CREATE TABLE IF NOT EXISTS roles (
    id INTEGER PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS menus (
    id INTEGER PRIMARY KEY,
    code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    position INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS role_menus (
    role_id INTEGER NOT NULL REFERENCES roles(id),
    menu_id INTEGER NOT NULL REFERENCES menus(id),
    PRIMARY KEY(role_id,menu_id)
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    role_id INTEGER NOT NULL REFERENCES roles(id)
);
CREATE TABLE IF NOT EXISTS annotation_events (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id),
    actor_id INTEGER NOT NULL REFERENCES users(id),
    image_path TEXT NOT NULL,
    box_count INTEGER NOT NULL CHECK(box_count >= 0),
    saved_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS annotation_dataset_idx ON annotation_events(dataset_id,saved_at);
INSERT OR IGNORE INTO roles VALUES (1,'admin','本地管理员');
INSERT OR IGNORE INTO users VALUES (1,'admin','本机操作员',1);
INSERT OR IGNORE INTO menus VALUES (1,'home','首页',1),(2,'annotation','图像标注',2),
    (3,'train','模型训练',3),(4,'quantize','模型量化',4),(5,'infer','检测与评估',5),(6,'history','业务数据',6);
INSERT OR IGNORE INTO menus VALUES (7,'monitor','智能监测',7),(8,'records','记录与模型',8);
INSERT OR IGNORE INTO role_menus SELECT 1,id FROM menus;

CREATE TABLE IF NOT EXISTS watch_runs(
 id TEXT PRIMARY KEY, started TEXT NOT NULL, mode TEXT NOT NULL, source TEXT NOT NULL,
 model TEXT NOT NULL, threshold REAL NOT NULL, region TEXT NOT NULL, state TEXT NOT NULL,
 frames INTEGER DEFAULT 0,hits INTEGER DEFAULT 0,fps REAL DEFAULT 0, folder TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS watch_alerts(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES watch_runs(id) ON DELETE CASCADE,
 stamp TEXT NOT NULL, frame INTEGER NOT NULL, score REAL NOT NULL, image TEXT NOT NULL);
