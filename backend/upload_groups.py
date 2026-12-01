"""Index ZIP members and stream one sensor at a time. No eager archive expansion."""
import zipfile
from pathlib import PurePosixPath
import pandas as pd
from data_loader import SENSORS, MAX_ZIP_TOTAL,read_upload
from browser_csv import read_browser,COLS

def group_uploads(files):
    groups=[]; csvs={}
    for file in files:
        name=PurePosixPath(file.filename.replace('\\','/')).name
        ext=PurePosixPath(name).suffix.lower();stream=file.stream;stream.seek(0)
        if ext=='.zip':
            with zipfile.ZipFile(stream) as z:
                if sum(i.file_size for i in z.infolist())>MAX_ZIP_TOTAL:raise ValueError('ZIP 解壓縮後資料過大')
                folders={}
                for i in z.infolist():
                    p=PurePosixPath(i.filename.replace('\\','/'))
                    if p.is_absolute() or '..' in p.parts:raise ValueError('ZIP 包含不安全路徑')
                    if i.is_dir() or p.suffix.lower()!='.csv' or p.stem not in SENSORS:continue
                    if i.file_size>50*1024*1024:raise ValueError('單一感測器檔案超過 50 MB')
                    items=folders.setdefault(str(p.parent),{})
                    if p.name in items:raise ValueError('ZIP 內有重複感測器檔案')
                    items[p.name]=i
                for folder,items in folders.items():groups.append((name+(' / '+folder if folder!='.' else ''),'zip', (stream,items)))
        elif ext=='.csv':
            stream.seek(0,2);size=stream.tell();stream.seek(0)
            if size>50*1024*1024:raise ValueError('單一 CSV 超過 50 MB')
            try:browser=set(COLS).issubset(pd.read_csv(stream,nrows=0).columns)
            except (ValueError,UnicodeError):browser=False
            finally:stream.seek(0)
            if browser:groups.append((name,'browser',stream))
            else:
                if name in csvs:raise ValueError('CSV 檔名重複；不同行程請分別壓成 ZIP')
                csvs[name]=(stream,size)
        elif ext=='.json':groups.append((name,'json',stream))
        else:raise ValueError('不支援的檔案格式')
    if csvs:groups.append(('CSV 行程資料','csv',csvs))
    if not groups:raise ValueError('未找到感測器行程資料')
    return groups

def iter_frames(kind,raw):
    if kind=='zip':
        stream,items=raw;stream.seek(0)
        with zipfile.ZipFile(stream) as z:
            for name,i in items.items():
                with z.open(i) as f:
                    yield PurePosixPath(name).stem, pd.read_csv(f,low_memory=False) if i.file_size else pd.DataFrame()
    elif kind=='csv':
        for name,(stream,size) in raw.items():
            sensor=PurePosixPath(name).stem
            if sensor in SENSORS:
                stream.seek(0);yield sensor,pd.read_csv(stream,low_memory=False) if size else pd.DataFrame()
    elif kind=='browser':
        raw.seek(0);frames,_=read_browser(raw);yield from frames.items()
    elif kind=='json':
        raw.seek(0);yield from read_upload('recording.json',raw.read()).items()
    else:raise ValueError('不支援的資料格式')
