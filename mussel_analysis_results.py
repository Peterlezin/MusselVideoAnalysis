"""Окно результатов. Все надписи интерфейса на английском."""
from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QTabWidget,QWidget,QTableWidget,QTableWidgetItem,QHeaderView,QComboBox,QLineEdit,QPushButton,QFileDialog,QLabel,QMessageBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from mussel_results_data import load_results

class AnalysisResults(QDialog):
    def __init__(self,folder,parent=None):
        super().__init__(parent); self.folder=Path(folder)
        self.s,self.t,self.e,self.p,self.summary=load_results(folder)
        self.setWindowTitle('Analysis Results - '+Path(self.s['source'].replace('\\','/')).stem); self.resize(1150,800)
        layout=QVBoxLayout(self); self.tabs=QTabWidget(); layout.addWidget(self.tabs)
        self.summary_tab(); self.population_tab(); self.aggregates_tab(); self.events_tab(); self.patterns_tab()
        b=QPushButton('Close'); b.clicked.connect(self.accept); layout.addWidget(b)
    def page(self,name):
        w=QWidget(); l=QVBoxLayout(w); self.tabs.addTab(w,name); return l
    def table(self,l,df):
        w=QTableWidget(); l.addWidget(w); self.fill(w,df); return w
    def fill(self,w,df):
        w.setSortingEnabled(False); w.setRowCount(len(df)); w.setColumnCount(len(df.columns)); w.setHorizontalHeaderLabels(list(df.columns)); w.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for i,row in enumerate(df.itertuples(index=False,name=None)):
            for j,v in enumerate(row): w.setItem(i,j,QTableWidgetItem(str(v)))
        w.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents); w.horizontalHeader().setStretchLastSection(True)
    def export(self,l,fn):
        b=QPushButton('Export CSV'); l.addWidget(b)
        def save():
            path,_=QFileDialog.getSaveFileName(self,'Export CSV',str(self.folder/'results.csv'),'CSV (*.csv)')
            if path: fn().to_csv(path,index=False)
        b.clicked.connect(save)
    def figure(self,l):
        fig=Figure(layout='constrained'); canvas=FigureCanvasQTAgg(fig); l.addWidget(NavigationToolbar2QT(canvas,self)); l.addWidget(canvas,1); return fig,canvas
    def summary_tab(self):
        l=self.page('Summary'); display=self.summary.copy()
        # Округляем только отображение, не исходные данные и не экспорт.
        mask=display['Metric'].eq('Mean aggregate size')
        display.loc[mask,'Value']=display.loc[mask,'Value'].map(lambda v: f'{float(v):.1f}' if v!='N/A' else v)
        self.table(l,display); self.export(l,lambda:self.summary)
        l.addWidget(QLabel('Mean size: equal weight per aggregate ID. Merge/split are not dissolutions.'))
    def population_tab(self):
        l=self.page('Population'); fig,c=self.figure(l); axes=fig.subplots(3,1,sharex=True); x=self.p['Time (h)']
        for ax,cols,y in zip(axes,[['Total aggregates','Temporary aggregates','Permanent aggregates'],['Aggregated (%)','Solitary (%)'],[k for k in self.p if k.startswith('N=')]],['Aggregates','Individuals (%)','Aggregates by size']):
            for col in cols: ax.step(x,self.p[col],where='post',label=col)
            ax.set_ylabel(y); ax.grid(alpha=.2); ax.legend(loc='upper left',fontsize=8) if cols else None
        axes[1].set_ylim(0,100); axes[-1].set_xlabel('Time (h)'); self.export(l,lambda:self.p.reset_index())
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
        ax.set_yticks(range(len(ids)),ids); ax.invert_yaxis(); ax.set_xlabel('Time (h)'); ax.set_title('Aggregate lifetime (hatched = permanent)'); fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,label='Individuals')
        sel=QComboBox(); sel.addItems(ids); l.addWidget(sel); table=self.table(l,pd.DataFrame())
        def update():
            g=self.t[self.t.aggregate_id==sel.currentText()].sort_values('frame'); g=g[g.members.ne(g.members.shift())|g.permanent.ne(g.permanent.shift())].copy(); g.insert(0,'Time (h)',(g.frame*dt).map(lambda v: f'{v:.1f}')); self.fill(table,g)
        sel.currentTextChanged.connect(update); update(); self.export(l,lambda:self.t)
    def events_tab(self):
        l=self.page('Events'); row=QHBoxLayout(); l.addLayout(row); kind=QComboBox(); kind.addItems(['All events']+sorted(self.e.event.unique())); gid=QComboBox(); gid.addItems(['All aggregates']+sorted(self.t.aggregate_id.unique())); row.addWidget(kind); row.addWidget(gid); table=self.table(l,pd.DataFrame())
        def filtered():
            e=self.e.copy(); dt=self.s['seconds_per_frame']; e.insert(1,'Onset (s)',e.onset_frame*dt); e.insert(2,'Confirmed (s)',e.confirmed_frame*dt)
            if kind.currentIndex(): e=e[e.event==kind.currentText()]
            if gid.currentIndex(): e=e[e.apply(lambda r:gid.currentText() in (str(r.parents)+';'+str(r.children)).split(';'),axis=1)]
            return e
        def update(): self.fill(table,filtered())
        kind.currentTextChanged.connect(update); gid.currentTextChanged.connect(update); update(); self.export(l,filtered)
    def patterns_tab(self):
        l=self.page('Patterns'); df=pd.DataFrame([(x,'Not calculated','N/A') for x in ['Meetings','Collisions','Divergence','Avoidance','Pursuit']],columns=['Pattern','Count','Relative frequency']); self.table(l,df); l.addWidget(QLabel('Behavioral event detection is not yet available in this analysis version.')); l.addStretch(); self.export(l,lambda:df)
