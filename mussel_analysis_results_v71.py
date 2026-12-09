"""Окно результатов. Все надписи интерфейса на английском."""
from pathlib import Path
from PySide6.QtCore import Qt
import pandas as pd
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QTabWidget,QWidget,QTableWidget,QTableWidgetItem,QHeaderView,QComboBox,QLineEdit,QPushButton,QFileDialog,QLabel,QMessageBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from mussel_results_data_v7 import load_results
from mussel_results_language_v7 import translate

class AnalysisResults(QDialog):
    def __init__(self,folder,parent=None,language="English"):
        super().__init__(parent); self.folder=Path(folder); self.language=language
        self.s,self.t,self.e,self.p,self.summary=load_results(folder)
        self.setWindowTitle('Analysis Results - '+Path(self.s['source'].replace('\\','/')).stem); self.resize(1150,800)
        layout=QVBoxLayout(self); self.tabs=QTabWidget(); layout.addWidget(self.tabs)
        self.summary_tab(); self.population_tab(); self.aggregates_tab(); self.events_tab(); self.patterns_tab()
        b=QPushButton('Close'); b.clicked.connect(self.accept); b.setFixedWidth(110); layout.addWidget(b,alignment=Qt.AlignmentFlag.AlignRight)
    def tr_result(self,value):
        return translate(value,self.language)
    def page(self,name):
        w=QWidget(); l=QVBoxLayout(w); self.tabs.addTab(w,name); return l
    def table(self,l,df):
        w=QTableWidget(); l.addWidget(w); self.fill(w,df); return w
    def fill(self,w,df):
        w.setSortingEnabled(False); w.setRowCount(len(df)); w.setColumnCount(len(df.columns)); w.setHorizontalHeaderLabels([self.tr_result(x) for x in df.columns]); w.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for i,row in enumerate(df.itertuples(index=False,name=None)):
            for j,v in enumerate(row): w.setItem(i,j,QTableWidgetItem(str(self.tr_result(v))))
        w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents); w.horizontalHeader().setStretchLastSection(True)
    def export(self,l,fn):
        b=QPushButton('Export CSV'); b.setFixedWidth(110); l.addWidget(b,alignment=Qt.AlignmentFlag.AlignHCenter)
        def save():
            path,_=QFileDialog.getSaveFileName(self,'Export CSV',str(self.folder/'results.csv'),'CSV (*.csv)')
            if path: fn().to_csv(path,index=False)
        b.clicked.connect(save)
    def figure(self,l):
        fig=Figure(layout='constrained'); canvas=FigureCanvasQTAgg(fig); l.addWidget(NavigationToolbar2QT(canvas,self)); l.addWidget(canvas,1); return fig,canvas
    def summary_tab(self):
        l=self.page('Summary'); display=self.summary.copy()
        # Округляем только отображение, не исходные данные и не экспорт.
        display['Value']=display['Value'].astype(object)
        mask=display['Metric'].eq('Mean aggregate size')
        display.loc[mask,'Value']=display.loc[mask,'Value'].map(lambda v: f'{float(v):.1f}' if v!='N/A' else v)
        self.table(l,display); self.export(l,lambda:self.summary)
        l.addWidget(QLabel('Mean size: equal weight per aggregate ID. Merge/split are not dissolutions.'))
    def population_tab(self):
        l=self.page('Population'); fig,c=self.figure(l); axes=fig.subplots(3,1,sharex=True); x=self.p['Time (h)']
        for ax,cols,y in zip(axes,[['Total aggregates','Temporary aggregates','Permanent aggregates'],['Aggregated (%)','Solitary (%)'],[k for k in self.p if k.startswith('N=')]],['Aggregates','Individuals (%)','Aggregates by size']):
            for col in cols: ax.step(x,self.p[col],where='post',label=self.tr_result(col))
            ax.set_ylabel(self.tr_result(y)); ax.grid(alpha=.2); ax.legend(loc='upper left',fontsize=8) if cols else None
        axes[1].set_ylim(0,100); axes[-1].set_xlabel(self.tr_result('Time (h)')); self.export(l,lambda:self.p.reset_index())
    def aggregates_tab(self):
        l=self.page('Aggregates'); fig,c=self.figure(l); ax=fig.subplots(); dt=self.s['seconds_per_frame']/3600
        from matplotlib import colormaps
        from matplotlib.colors import Normalize
        from matplotlib.cm import ScalarMappable
        norm=Normalize(2,max(3,int(self.t['size'].max())) if len(self.t) else 3); cmap=colormaps['viridis']; ids=[]
        for y,(gid,g) in enumerate(self.t.groupby('aggregate_id')):
            ids.append(gid); g=g.sort_values('frame'); change=(g['size'].ne(g['size'].shift())|g.permanent.ne(g.permanent.shift())|g.frame.diff().ne(1)).cumsum()
            for _,r in g.groupby(change):
                ax.barh(y,(r.frame.iloc[-1]-r.frame.iloc[0]+1)*dt,left=r.frame.iloc[0]*dt,height=.7,color=cmap(norm(r['size'].iloc[0])),hatch='//' if r.permanent.iloc[0] else None)
        ax.set_yticks(range(len(ids)),ids); ax.invert_yaxis(); ax.set_xlabel(self.tr_result('Time (h)')); ax.set_title(self.tr_result('Aggregate lifetime (hatched = permanent)')); fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,label=self.tr_result('Individuals'))
        sel=QComboBox(); sel.addItems(ids); l.addWidget(sel); table=self.table(l,pd.DataFrame())
        def update():
            g=self.t[self.t.aggregate_id==sel.currentText()].sort_values('frame'); g=g[g.members.ne(g.members.shift())|g.permanent.ne(g.permanent.shift())].copy(); g.insert(0,'Time (h)',(g.frame*dt).map(lambda v: f'{v:.1f}')); self.fill(table,g)
        sel.currentTextChanged.connect(update); update(); self.export(l,lambda:self.t)
    def events_tab(self):
        l=self.page('Events'); events=self.e.copy(); path=self.folder/'patterns'
        if (path/'meetings.csv').exists():
            extra=[]
            for z in pd.read_csv(path/'meetings.csv').itertuples():
                extra.append(dict(event=z.kind,onset_frame=z.start_frame,confirmed_frame=z.end_frame,parents=z.aggregate_id if pd.notna(z.aggregate_id) else '',children='',notes=f'{z.id_a};{z.id_b}' if pd.notna(z.id_b) else str(z.id_a),outcome=z.outcome))
            for z in pd.read_csv(path/'collision_audit.csv').dropna(subset=['collision_id']).itertuples():
                if pd.notna(z.duplicate_of): continue
                extra.append(dict(event=z.kind,onset_frame=z.start_frame,confirmed_frame=z.end_frame,parents=z.aggregate_id if pd.notna(z.aggregate_id) else '',children='',notes=f'{z.id_a};{z.id_b}' if pd.notna(z.id_b) else str(z.id_a),outcome=z.outcome))
            for z in pd.read_csv(path/'chain_reactions.csv').itertuples():
                extra.append(dict(event=z.pattern,onset_frame=z.frame,confirmed_frame=z.frame,parents='',children='',notes=str(z.individual),outcome=z.outcome))
            events=pd.concat([events,pd.DataFrame(extra)],ignore_index=True).fillna('').sort_values('onset_frame')
        row=QHBoxLayout(); l.addLayout(row); kind=QComboBox(); kind.addItems(['All events']+sorted(events.event.unique())); gid=QComboBox(); gid.addItems(['All aggregates']+sorted(self.t.aggregate_id.unique())); row.addWidget(kind); row.addWidget(gid); table=self.table(l,pd.DataFrame())
        def filtered():
            e=events.copy(); dt=self.s['seconds_per_frame']; e.insert(1,'Onset (s)',e.onset_frame*dt); e.insert(2,'Confirmed / end (s)',e.confirmed_frame*dt)
            if kind.currentIndex(): e=e[e.event==kind.currentText()]
            if gid.currentIndex(): e=e[e.apply(lambda r:gid.currentText() in (str(r.parents)+';'+str(r.children)).split(';'),axis=1)]
            return e
        def update(): self.fill(table,filtered())
        kind.currentTextChanged.connect(update); gid.currentTextChanged.connect(update); update(); self.export(l,filtered)
    def patterns_tab(self):
        l=self.page('Patterns'); path=self.folder/'patterns'
        if not (path/'patterns_summary.csv').exists():
            l.addWidget(QLabel('Behavioral events not calculated. Reanalyze to obtain results.')); return
        ch=pd.read_csv(path/'meeting_chains.csv'); df=pd.read_csv(path/'patterns_summary.csv')
        counts=ch.groupby(['kind','status']).size().reset_index(name='Meetings')
        self.table(l,counts); self.export(l,lambda:counts)
        display=df.rename(columns={'kind':'Meeting type','pattern':'Pattern','count':'Event count (all)','resolved_meetings':'Resolved meetings with pattern','denominator':'Resolved meetings (total)','percent':'Meetings (%)'})
        display['Meetings (%)']=display['Meetings (%)'].map(lambda v:f'{v:.1f}' if pd.notna(v) else 'N/A')
        self.table(l,display); self.export(l,lambda:df)
        for name in ['collision_summary','chain_reactions']:
            data=pd.read_csv(path/f'{name}.csv'); l.addWidget(QLabel(name.replace('_',' ').title())); self.table(l,data); self.export(l,lambda data=data:data)
