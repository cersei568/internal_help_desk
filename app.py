import streamlit as st
import sqlite3
import pandas as pd
import time
import datetime
import uuid
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import plotly.express as px
import plotly.graph_objects as go
import os

# PDF processing
try:
    import fitz  # PyMuPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# Configuration
DB_PATH = "helpdesk.db"
KB_DIR = "kb_docs"

PRIORITY_SLAS = {
    "low": 72 * 3600,
    "medium": 24 * 3600,
    "high": 4 * 3600
}

CATEGORIES = [
    "Payroll", "Benefits", "Leave/Time-off", "Onboarding",
    "Offboarding", "Policy", "IT Access", "Other"
]

STATUS_OPTIONS = ["open", "in_progress", "pending", "resolved", "closed"]

os.makedirs(KB_DIR, exist_ok=True)

# Database helpers
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS tickets (
            id TEXT PRIMARY KEY,
            created_at INTEGER,
            updated_at INTEGER,
            requester TEXT,
            email TEXT,
            subject TEXT,
            description TEXT,
            category TEXT,
            priority TEXT,
            status TEXT,
            assignee TEXT,
            sla_target INTEGER,
            sla_breached INTEGER DEFAULT 0,
            resolution_notes TEXT DEFAULT ''
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS kb_docs (
            id TEXT PRIMARY KEY,
            title TEXT,
            content TEXT,
            category TEXT DEFAULT 'General',
            created_at INTEGER
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS comments (
            id TEXT PRIMARY KEY,
            ticket_id TEXT,
            author TEXT,
            comment TEXT,
            created_at INTEGER,
            FOREIGN KEY(ticket_id) REFERENCES tickets(id)
        )
    ''')
    conn.commit()
    conn.close()

def run_query(query: str, params=()):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(query, params)
    results = c.fetchall()
    conn.commit()
    conn.close()
    return results

# Ticket operations
def create_ticket(requester, email, subject, description, category, priority):
    tid = str(uuid.uuid4())[:8]
    now = int(time.time())
    sla_target = now + PRIORITY_SLAS.get(priority, PRIORITY_SLAS['low'])
    run_query('''
        INSERT INTO tickets (id, created_at, updated_at, requester, email, subject, description, category, priority, status, assignee, sla_target)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (tid, now, now, requester, email, subject, description, category, priority, 'open', '', sla_target))
    return tid

def get_ticket_by_id(tid):
    rows = run_query('SELECT * FROM tickets WHERE id=?', (tid,))
    if rows:
        cols = ["id","created_at","updated_at","requester","email","subject","description","category","priority","status","assignee","sla_target","sla_breached","resolution_notes"]
        return dict(zip(cols, rows[0]))
    return None

def list_tickets(status_filter=None, category_filter=None, priority_filter=None):
    query = 'SELECT * FROM tickets WHERE 1=1'
    params = []
    if status_filter and status_filter != "All":
        query += ' AND status=?'
        params.append(status_filter)
    if category_filter and category_filter != "All":
        query += ' AND category=?'
        params.append(category_filter)
    if priority_filter and priority_filter != "All":
        query += ' AND priority=?'
        params.append(priority_filter)
    query += ' ORDER BY created_at DESC'
    
    rows = run_query(query, tuple(params))
    cols = ["id","created_at","updated_at","requester","email","subject","description","category","priority","status","assignee","sla_target","sla_breached","resolution_notes"]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    if not df.empty:
        df['created_at_dt'] = pd.to_datetime(df['created_at'], unit='s')
        df['sla_target_dt'] = pd.to_datetime(df['sla_target'], unit='s')
        df['time_remaining'] = df.apply(lambda x: calculate_time_remaining(x['sla_target'], x['status']), axis=1)
    return df

def calculate_time_remaining(sla_target, status):
    if status in ['resolved', 'closed']:
        return "Completed"
    now = int(time.time())
    diff = sla_target - now
    if diff < 0:
        hours_over = abs(diff) // 3600
        return f"BREACHED ({hours_over}h over)"
    hours = diff // 3600
    mins = (diff % 3600) // 60
    return f"{hours}h {mins}m"

def update_ticket_status(tid, status=None, assignee=None, resolution_notes=None):
    now = int(time.time())
    updates = []
    params = []
    
    if status:
        updates.append("status=?")
        params.append(status)
    if assignee is not None:
        updates.append("assignee=?")
        params.append(assignee)
    if resolution_notes is not None:
        updates.append("resolution_notes=?")
        params.append(resolution_notes)
    
    updates.append("updated_at=?")
    params.append(now)
    params.append(tid)
    
    query = f"UPDATE tickets SET {', '.join(updates)} WHERE id=?"
    run_query(query, tuple(params))
    return True

def check_and_update_slas():
    now = int(time.time())
    rows = run_query('SELECT id, sla_target, status FROM tickets WHERE sla_breached=0 AND status NOT IN ("resolved", "closed")')
    for r in rows:
        tid, sla_target, status = r
        if now > sla_target:
            run_query('UPDATE tickets SET sla_breached=1 WHERE id=?', (tid,))

def add_comment(ticket_id, author, comment):
    comment_id = str(uuid.uuid4())
    now = int(time.time())
    run_query('INSERT INTO comments (id, ticket_id, author, comment, created_at) VALUES (?, ?, ?, ?, ?)',
              (comment_id, ticket_id, author, comment, now))

def get_comments(ticket_id):
    rows = run_query('SELECT author, comment, created_at FROM comments WHERE ticket_id=? ORDER BY created_at ASC', (ticket_id,))
    return [{'author': r[0], 'comment': r[1], 'created_at': r[2]} for r in rows]

# Knowledge base
def add_kb_doc(title: str, content: str, category: str = "General"):
    doc_id = str(uuid.uuid4())
    now = int(time.time())
    run_query('INSERT INTO kb_docs (id, title, content, category, created_at) VALUES (?, ?, ?, ?, ?)', 
              (doc_id, title, content, category, now))
    return doc_id

def list_kb_docs():
    rows = run_query('SELECT id, title, content, category, created_at FROM kb_docs ORDER BY created_at DESC')
    cols = ["id","title","content","category","created_at"]
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    if not df.empty:
        df['created_at_dt'] = pd.to_datetime(df['created_at'], unit='s')
    return df

def kb_search(query: str, top_k=5):
    df = list_kb_docs()
    if df.empty:
        return []
    docs = df['content'].tolist()
    titles = df['title'].tolist()
    categories = df['category'].tolist()
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X = vectorizer.fit_transform(docs)
    qv = vectorizer.transform([query])
    sims = linear_kernel(qv, X).flatten()
    top_idx = sims.argsort()[::-1][:top_k]
    
    results = []
    for i in top_idx:
        if sims[i] > 0:
            results.append({
                'title': titles[i], 
                'content': docs[i], 
                'category': categories[i],
                'score': float(sims[i])
            })
    return results

def extract_text_from_pdf(pdf_bytes) -> str:
    if not PDF_AVAILABLE:
        st.error("PDF support requires PyMuPDF. Install: pip install pymupdf")
        return ""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# Analytics
def get_ticket_stats(df):
    if df.empty:
        return {}
    
    return {
        'total': len(df),
        'open': len(df[df['status'] == 'open']),
        'in_progress': len(df[df['status'] == 'in_progress']),
        'resolved': len(df[df['status'] == 'resolved']),
        'breached': len(df[df['sla_breached'] == 1]),
        'avg_resolution_time': calculate_avg_resolution_time(df)
    }

def calculate_avg_resolution_time(df):
    resolved = df[df['status'].isin(['resolved', 'closed'])]
    if resolved.empty:
        return 0
    avg_seconds = (resolved['updated_at'] - resolved['created_at']).mean()
    return avg_seconds / 3600  # hours

# Streamlit UI
def main():
    st.set_page_config(
        page_title="Enterprise Help Desk", 
        layout='wide',
        initial_sidebar_state='expanded',
        page_icon="⚡"
    )
    
    # Professional Yellow Theme CSS
    st.markdown("""
        <style>
        /* Main color scheme - Professional yellows and golds */
        :root {
            --primary-gold: #F5A623;
            --dark-gold: #D4941D;
            --light-gold: #FDB44B;
            --cream: #FFF9E6;
            --dark-text: #2C2416;
            --gray: #5A5A5A;
        }
        
        /* Main content area */
        .main {
            background: linear-gradient(135deg, #FFF9E6 0%, #FFFBF0 100%);
        }
        
        /* Header styling */
        .main-header {
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(135deg, #F5A623 0%, #D4941D 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.5rem;
            letter-spacing: -0.5px;
        }
        
        .subheader {
            color: #5A5A5A;
            font-size: 1.1rem;
            margin-bottom: 2rem;
        }
        
        /* Metric cards */
        .metric-card {
            background: linear-gradient(135deg, #F5A623 0%, #FDB44B 100%);
            padding: 1.8rem;
            border-radius: 12px;
            color: white;
            box-shadow: 0 4px 15px rgba(245, 166, 35, 0.3);
            transition: transform 0.2s;
        }
        
        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(245, 166, 35, 0.4);
        }
        
        /* Status badges */
        .status-open {
            background: #FDB44B;
            color: #2C2416;
            padding: 4px 12px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        
        .status-resolved {
            background: #51CF66;
            color: white;
            padding: 4px 12px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        
        .status-breached {
            background: #FF6B6B;
            color: white;
            padding: 4px 12px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        
        /* Priority badges */
        .priority-high {
            background: #FF6B6B;
            color: white;
            padding: 4px 10px;
            border-radius: 15px;
            font-weight: 700;
            font-size: 0.75rem;
        }
        
        .priority-medium {
            background: #F5A623;
            color: white;
            padding: 4px 10px;
            border-radius: 15px;
            font-weight: 700;
            font-size: 0.75rem;
        }
        
        .priority-low {
            background: #4DABF7;
            color: white;
            padding: 4px 10px;
            border-radius: 15px;
            font-weight: 700;
            font-size: 0.75rem;
        }
        
        /* Cards and containers */
        .info-card {
            background: white;
            border-left: 4px solid #F5A623;
            padding: 1.5rem;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            margin: 1rem 0;
        }
        
        .warning-card {
            background: #FFF3CD;
            border-left: 4px solid #F5A623;
            padding: 1.5rem;
            border-radius: 8px;
            color: #856404;
        }
        
        .success-card {
            background: #D4EDDA;
            border-left: 4px solid #51CF66;
            padding: 1.5rem;
            border-radius: 8px;
            color: #155724;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #2C2416 0%, #3D3123 100%);
        }
        
        [data-testid="stSidebar"] * {
            color: #FFF9E6 !important;
        }
        
        /* Buttons */
        .stButton>button {
            background: linear-gradient(135deg, #F5A623 0%, #D4941D 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 0.6rem 1.5rem;
            font-weight: 600;
            box-shadow: 0 2px 8px rgba(245, 166, 35, 0.3);
            transition: all 0.2s;
        }
        
        .stButton>button:hover {
            background: linear-gradient(135deg, #D4941D 0%, #B5801A 100%);
            box-shadow: 0 4px 12px rgba(245, 166, 35, 0.4);
            transform: translateY(-1px);
        }
        
        /* Metrics */
        [data-testid="stMetricValue"] {
            font-size: 2.2rem;
            font-weight: 700;
            color: #2C2416;
        }
        
        [data-testid="stMetricLabel"] {
            color: #5A5A5A;
            font-weight: 600;
        }
        
        /* Tables */
        [data-testid="stDataFrame"] {
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        
        /* Forms */
        .stTextInput>div>div>input,
        .stTextArea>div>div>textarea,
        .stSelectbox>div>div>select {
            border: 2px solid #F5A623;
            border-radius: 6px;
            padding: 0.6rem;
        }
        
        .stTextInput>div>div>input:focus,
        .stTextArea>div>div>textarea:focus {
            border-color: #D4941D;
            box-shadow: 0 0 0 2px rgba(245, 166, 35, 0.2);
        }
        
        /* Expanders */
        .streamlit-expanderHeader {
            background: white;
            border-left: 3px solid #F5A623;
            border-radius: 6px;
            font-weight: 600;
        }
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: white;
            border-radius: 8px 8px 0 0;
            color: #5A5A5A;
            font-weight: 600;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #F5A623 0%, #FDB44B 100%);
            color: white;
        }
        
        /* Dividers */
        hr {
            border-color: #F5A623;
            opacity: 0.3;
        }
        </style>
    """, unsafe_allow_html=True)
    
    init_db()
    check_and_update_slas()

    # Sidebar
    with st.sidebar:
        st.markdown("# ⚡ Enterprise Help Desk")
        st.markdown("---")
        
        page = st.radio(
            "Navigation",
            ["Dashboard", "Submit Ticket", "Ticket Queue", "Knowledge Base", "Analytics", "Admin Panel"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Quick stats in sidebar
        df = list_tickets()
        stats = get_ticket_stats(df)
        
        st.markdown("### Quick Stats")
        st.metric("Total Tickets", stats.get('total', 0))
        st.metric("Open", stats.get('open', 0))
        st.metric("SLA Breached", stats.get('breached', 0))
        
        st.markdown("---")
        st.caption("v2.0 | Professional Edition")

    # Main content
    if page == 'Dashboard':
        st.markdown('<p class="main-header">Help Desk Dashboard</p>', unsafe_allow_html=True)
        st.markdown('<p class="subheader">Real-time overview of support operations</p>', unsafe_allow_html=True)
        
        df = list_tickets()
        stats = get_ticket_stats(df)
        
        # Metrics row
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Tickets", stats.get('total', 0), help="All time tickets")
        with col2:
            st.metric("Open", stats.get('open', 0), help="Awaiting assignment")
        with col3:
            st.metric("In Progress", stats.get('in_progress', 0), help="Currently being worked on")
        with col4:
            st.metric("Resolved", stats.get('resolved', 0), help="Successfully closed")
        with col5:
            breach_delta = f"-{stats.get('breached', 0)}" if stats.get('breached', 0) > 0 else "0"
            st.metric("SLA Breach", stats.get('breached', 0), delta=breach_delta, delta_color="inverse")
        
        st.markdown("---")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            if not df.empty:
                priority_counts = df['priority'].value_counts()
                fig = go.Figure(data=[go.Pie(
                    labels=priority_counts.index,
                    values=priority_counts.values,
                    hole=0.4,
                    marker=dict(colors=['#FF6B6B', '#F5A623', '#4DABF7']),
                    textinfo='label+percent'
                )])
                fig.update_layout(
                    title="Tickets by Priority",
                    showlegend=True,
                    height=350
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No ticket data available")
        
        with col2:
            if not df.empty:
                status_counts = df['status'].value_counts()
                fig = go.Figure(data=[go.Bar(
                    x=status_counts.index,
                    y=status_counts.values,
                    marker=dict(
                        color=['#FDB44B', '#F5A623', '#FFD93D', '#51CF66', '#4DABF7'],
                        line=dict(color='#D4941D', width=2)
                    )
                )])
                fig.update_layout(
                    title="Tickets by Status",
                    xaxis_title="Status",
                    yaxis_title="Count",
                    height=350
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No ticket data available")
        
        st.markdown("---")
        
        # Recent activity
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("### Recent Tickets")
            if not df.empty:
                recent = df.head(10)[['id', 'subject', 'category', 'priority', 'status', 'time_remaining']]
                recent.columns = ['ID', 'Subject', 'Category', 'Priority', 'Status', 'SLA']
                st.dataframe(recent, use_container_width=True, hide_index=True, height=400)
            else:
                st.markdown('<div class="info-card">No tickets yet. Submit your first ticket to get started!</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown("### Quick Actions")
            
            if st.button("Create New Ticket", use_container_width=True):
                st.switch_page
            
            st.markdown("---")
            
            # SLA Alerts
            if not df.empty:
                breached = df[df['sla_breached'] == 1]
                if not breached.empty:
                    st.markdown("### SLA Alerts")
                    for _, ticket in breached.head(5).iterrows():
                        st.markdown(f'<div class="warning-card"><strong>#{ticket["id"]}</strong><br>{ticket["subject"][:50]}...</div>', unsafe_allow_html=True)

    elif page == 'Submit Ticket':
        st.markdown('<p class="main-header">Submit New Ticket</p>', unsafe_allow_html=True)
        st.markdown('<p class="subheader">Get help from our support team</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            with st.form('ticket_form', clear_on_submit=True):
                st.markdown("### Ticket Details")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    requester = st.text_input('Your Name', placeholder="John Doe")
                with col_b:
                    email = st.text_input('Your Email', placeholder="john.doe@company.com")
                
                subject = st.text_input('Subject', placeholder="Brief description of your request")
                description = st.text_area('Description', height=200, 
                                          placeholder="Please provide detailed information about your request or issue...")
                
                col_c, col_d = st.columns(2)
                with col_c:
                    category = st.selectbox('Category', CATEGORIES)
                with col_d:
                    priority = st.selectbox('Priority', ['low','medium','high'])
                
                st.markdown("---")
                
                col_submit, col_clear = st.columns([3, 1])
                with col_submit:
                    submit = st.form_submit_button('Submit Ticket', use_container_width=True, type="primary")
                with col_clear:
                    clear = st.form_submit_button('Clear', use_container_width=True)
                
                if submit:
                    if not all([requester, email, subject, description]):
                        st.error("Please fill in all required fields")
                    else:
                        tid = create_ticket(requester, email, subject, description, category, priority)
                        st.markdown(f'<div class="success-card"><strong>Ticket Created Successfully!</strong><br>Your ticket ID is: <strong>{tid}</strong><br>You will receive updates via email.</div>', unsafe_allow_html=True)
                        st.balloons()
        
        with col2:
            st.markdown('<div class="info-card"><h4>Before You Submit</h4><ul><li>Check the Knowledge Base for quick answers</li><li>Provide as much detail as possible</li><li>Include any relevant screenshots or documents</li><li>Select the appropriate priority level</li></ul></div>', unsafe_allow_html=True)
            
            st.markdown("---")
            st.markdown("### Knowledge Base Search")
            quick_search = st.text_input("Search for solutions", placeholder="e.g., How to reset password")
            if quick_search:
                results = kb_search(quick_search, top_k=3)
                if results:
                    st.success(f"Found {len(results)} articles")
                    for r in results:
                        with st.expander(f"{r['title']} ({r['score']:.0%})"):
                            st.write(r['content'][:200] + "...")
                else:
                    st.info("No articles found. Submit a ticket for help.")

    elif page == 'Ticket Queue':
        st.markdown('<p class="main-header">Ticket Queue</p>', unsafe_allow_html=True)
        st.markdown('<p class="subheader">Manage and track all support tickets</p>', unsafe_allow_html=True)
        
        # Filters
        col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
        with col1:
            status_filter = st.selectbox('Status', ['All'] + STATUS_OPTIONS)
        with col2:
            category_filter = st.selectbox('Category', ['All'] + CATEGORIES)
        with col3:
            priority_filter = st.selectbox('Priority', ['All', 'low', 'medium', 'high'])
        with col4:
            st.write("")
            st.write("")
            if st.button("Refresh", use_container_width=True):
                st.rerun()
        
        df = list_tickets(
            status_filter if status_filter != "All" else None,
            category_filter if category_filter != "All" else None,
            priority_filter if priority_filter != "All" else None
        )
        
        if not df.empty:
            # Display summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Filtered Results", len(df))
            with col2:
                breached_filtered = len(df[df['sla_breached'] == 1])
                st.metric("Breached in View", breached_filtered)
            with col3:
                open_filtered = len(df[df['status'] == 'open'])
                st.metric("Open in View", open_filtered)
            
            st.markdown("---")
            
            # Display tickets
            display_df = df[['id', 'created_at_dt', 'requester', 'subject', 'category', 'priority', 'status', 'assignee', 'time_remaining']].copy()
            display_df.columns = ['ID', 'Created', 'Requester', 'Subject', 'Category', 'Priority', 'Status', 'Assignee', 'SLA']
            
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                height=400
            )
            
            # Ticket management
            st.markdown("---")
            st.markdown("### Ticket Management")
            
            ticket_ids = df['id'].tolist()
            selected_ticket_id = st.selectbox("Select ticket:", ticket_ids, format_func=lambda x: f"#{x} - {df[df['id']==x]['subject'].iloc[0][:50]}")
            
            if selected_ticket_id:
                ticket = get_ticket_by_id(selected_ticket_id)
                if ticket:
                    col_left, col_right = st.columns([2, 1])
                    
                    with col_left:
                        st.markdown(f"### {ticket['subject']}")
                        st.markdown(f"**Description:** {ticket['description']}")
                        st.markdown(f"**Requester:** {ticket['requester']} ({ticket['email']})")
                        
                        st.markdown("---")
                        st.markdown("### Comments")
                        comments = get_comments(selected_ticket_id)
                        if comments:
                            for c in comments:
                                st.markdown(f'<div class="info-card"><strong>{c["author"]}</strong> - {datetime.datetime.fromtimestamp(c["created_at"]).strftime("%Y-%m-%d %H:%M")}<br>{c["comment"]}</div>', unsafe_allow_html=True)
                        else:
                            st.info("No comments yet")
                        
                        with st.form(f"comment_{selected_ticket_id}"):
                            author = st.text_input("Your name")
                            comment = st.text_area("Add comment")
                            if st.form_submit_button("Add Comment"):
                                if author and comment:
                                    add_comment(selected_ticket_id, author, comment)
                                    st.success("Comment added!")
                                    st.rerun()
                    
                    with col_right:
                        st.markdown("### Update Ticket")
                        
                        with st.form(f"update_{selected_ticket_id}"):
                            new_status = st.selectbox("Status", STATUS_OPTIONS, index=STATUS_OPTIONS.index(ticket['status']))
                            new_assignee = st.text_input("Assignee", value=ticket['assignee'])
                            resolution = st.text_area("Resolution Notes", value=ticket.get('resolution_notes', ''))
                            
                            if st.form_submit_button("Update", use_container_width=True):
                                update_ticket_status(selected_ticket_id, new_status, new_assignee, resolution)
                                st.success("Updated!")
                                st.rerun()
                        
                        st.markdown("---")
                        st.markdown("### Ticket Info")
                        st.markdown(f"**ID:** {ticket['id']}")
                        st.markdown(f"**Category:** {ticket['category']}")
                        priority_badge = f'<span class="priority-{ticket["priority"]}">{ticket["priority"].upper()}</span>'
                        st.markdown(f"**Priority:** {priority_badge}", unsafe_allow_html=True)
                        st.markdown(f"**Created:** {datetime.datetime.fromtimestamp(ticket['created_at']).strftime('%Y-%m-%d %H:%M')}")
                        
                        if ticket['sla_breached']:
                            st.markdown('<span class="status-breached">SLA BREACHED</span>', unsafe_allow_html=True)
                        else:
                            st.markdown('<span class="status-open">On Track</span>', unsafe_allow_html=True)
        else:
            st.info("No tickets found. Adjust filters or submit a new ticket.")

    elif page == 'Knowledge Base':
        st.markdown('<p class="main-header">Knowledge Base</p>', unsafe_allow_html=True)
        st.markdown('<p class="subheader">Self-service support resources</p>', unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(['Search', 'Browse', 'Add Document'])
        
        with tab1:
            st.markdown("### Search Knowledge Base")
            col1, col2 = st.columns([4, 1])
            with col1:
                search_query = st.text_input('Search', placeholder="What can we help you with?", label_visibility="collapsed")
            with col2:
                search_btn = st.button('Search', use_container_width=True)
            
            if search_btn and search_query:
                with st.spinner("Searching..."):
                    results = kb_search(search_query, top_k=5)
                
                if not results:
                    st.warning('No matching documents found.')
                else:
                    st.success(f"Found {len(results)} relevant articles")
                    for idx, r in enumerate(results, 1):
                        relevance = f"{r['score']*100:.0f}%"
                        with st.expander(f"#{idx} - {r['title']} ({r['category']}) - {relevance} match"):
                            st.markdown(r['content'])
        
        with tab2:
            st.markdown("### Browse Documents")
            kb_df = list_kb_docs()
            
            if not kb_df.empty:
                categories = kb_df['category'].unique().tolist()
                selected_cats = st.multiselect("Filter categories:", categories, default=categories)
                
                filtered_kb = kb_df[kb_df['category'].isin(selected_cats)]
                
                st.metric("Documents", len(filtered_kb))
                
                for _, doc in filtered_kb.iterrows():
                    with st.expander(f"{doc['title']} - {doc['category']}"):
                        st.caption(f"Created: {doc['created_at_dt'].strftime('%Y-%m-%d')}")
                        st.markdown(doc['content'])
            else:
                st.info("No documents available yet.")
        
        with tab3:
            st.markdown("### Add Knowledge Base Document")
            
            with st.form('add_kb', clear_on_submit=True):
                doc_title = st.text_input('Title', placeholder="e.g., How to Request Vacation Time")
                doc_category = st.selectbox('Category', CATEGORIES)
                
                input_method = st.radio("Input method:", ["Text", "File Upload"])
                
                content = ""
                if input_method == "Text":
                    content = st.text_area('Content', height=300, placeholder="Enter document content...")
                else:
                    uploaded = st.file_uploader('Upload file', type=['txt','pdf'])
                    if uploaded:
                        if uploaded.type == "application/pdf":
                            content = extract_text_from_pdf(uploaded.read())
                            st.text_area("Preview:", content[:500] + "...", height=200, disabled=True)
                        elif uploaded.type == "text/plain":
                            content = uploaded.read().decode("utf-8")
                            st.text_area("Preview:", content[:500] + "...", height=200, disabled=True)
                
                if st.form_submit_button('Add Document', use_container_width=True):
                    if not all([doc_title, content]):
                        st.error("Please provide title and content")
                    else:
                        add_kb_doc(doc_title, content, doc_category)
                        st.success(f"Document '{doc_title}' added!")
                        st.balloons()

    elif page == 'Analytics':
        st.markdown('<p class="main-header">Analytics & Insights</p>', unsafe_allow_html=True)
        st.markdown('<p class="subheader">Performance metrics and trends</p>', unsafe_allow_html=True)
        
        df = list_tickets()
        
        if df.empty:
            st.info("No data available. Submit tickets to see analytics.")
        else:
            stats = get_ticket_stats(df)
            
            # KPIs
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Tickets", stats['total'])
            with col2:
                resolution_rate = (stats['resolved'] / stats['total'] * 100) if stats['total'] > 0 else 0
                st.metric("Resolution Rate", f"{resolution_rate:.1f}%")
            with col3:
                st.metric("Avg Resolution Time", f"{stats['avg_resolution_time']:.1f}h")
            with col4:
                breach_rate = (stats['breached'] / stats['total'] * 100) if stats['total'] > 0 else 0
                st.metric("SLA Breach Rate", f"{breach_rate:.1f}%")
            
            st.markdown("---")
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                category_counts = df['category'].value_counts()
                fig = go.Figure(data=[go.Bar(
                    x=category_counts.values,
                    y=category_counts.index,
                    orientation='h',
                    marker=dict(color='#F5A623')
                )])
                fig.update_layout(title="Tickets by Category", height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                if 'created_at_dt' in df.columns:
                    df['date'] = df['created_at_dt'].dt.date
                    daily = df.groupby('date').size().reset_index(name='count')
                    
                    fig = go.Figure(data=[go.Scatter(
                        x=daily['date'],
                        y=daily['count'],
                        mode='lines+markers',
                        line=dict(color='#F5A623', width=3),
                        marker=dict(size=8, color='#D4941D')
                    )])
                    fig.update_layout(title="Tickets Over Time", height=400)
                    st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Detailed table
            st.markdown("### Detailed Ticket Data")
            export_df = df[['id', 'created_at_dt', 'requester', 'subject', 'category', 'priority', 'status', 'assignee']]
            st.dataframe(export_df, use_container_width=True, hide_index=True, height=400)

    elif page == 'Admin Panel':
        st.markdown('<p class="main-header">Admin Panel</p>', unsafe_allow_html=True)
        st.markdown('<p class="subheader">System configuration and management</p>', unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(['SLA Settings', 'System Info', 'Data Management'])
        
        with tab1:
            st.markdown("### SLA Configuration")
            st.markdown('<div class="info-card">Configure Service Level Agreement timeframes for each priority level</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Current Settings")
                st.markdown(f"**Low Priority:** {PRIORITY_SLAS['low'] // 3600} hours")
                st.markdown(f"**Medium Priority:** {PRIORITY_SLAS['medium'] // 3600} hours")
                st.markdown(f"**High Priority:** {PRIORITY_SLAS['high'] // 3600} hours")
            
            with col2:
                st.markdown("#### Update Settings")
                low_sla = st.number_input("Low Priority (hours)", value=72, min_value=1)
                medium_sla = st.number_input("Medium Priority (hours)", value=24, min_value=1)
                high_sla = st.number_input("High Priority (hours)", value=4, min_value=1)
                
                if st.button("Update SLA Settings"):
                    st.warning("Requires app restart to take effect")
        
        with tab2:
            st.markdown("### System Information")
            
            if os.path.exists(DB_PATH):
                db_size = os.path.getsize(DB_PATH) / 1024
            else:
                db_size = 0
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Database Size", f"{db_size:.2f} KB")
            with col2:
                st.metric("Total Tickets", len(list_tickets()))
            with col3:
                st.metric("KB Documents", len(list_kb_docs()))
            
            st.markdown("---")
            
            st.markdown("### Feature Status")
            col1, col2 = st.columns(2)
            with col1:
                pdf_status = "Enabled" if PDF_AVAILABLE else "Disabled"
                st.markdown(f"**PDF Support:** {pdf_status}")
            with col2:
                st.markdown(f"**Database:** SQLite")
        
        with tab3:
            st.markdown("### Data Management")
            
            st.markdown('<div class="warning-card"><strong>Warning:</strong> These actions are irreversible!</div>', unsafe_allow_html=True)
            
            st.markdown("---")
            
            if st.button("Export All Data"):
                df = list_tickets()
                if not df.empty:
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"helpdesk_export_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )
            
            st.markdown("---")
            
            if st.checkbox("I understand this will delete all data"):
                if st.button("Clear All Data", type="secondary"):
                    if os.path.exists(DB_PATH):
                        os.remove(DB_PATH)
                    init_db()
                    st.success("Database cleared and reinitialized")
                    st.rerun()

if __name__ == "__main__":
    main()