import os
import json
import mysql.connector
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def get_connection(db_name=None):
    config = {
        "host": os.getenv("DB_HOST", "localhost"),
        "user": os.getenv("DB_USER", "root"),
        "password": os.getenv("DB_PASSWORD", ""),
        "port": int(os.getenv("DB_PORT", 3306))
    }
    if db_name:
        config["database"] = db_name
    return mysql.connector.connect(**config)

# 1. System ke saare user databases fetch karne ke liye
def get_databases():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SHOW DATABASES")
    system_dbs = {"information_schema", "mysql", "performance_schema", "sys"}
    dbs = [row[0] for row in cursor.fetchall() if row[0] not in system_dbs]
    cursor.close()
    conn.close()
    return dbs

# 2. Selected database ki saari tables fetch karne ke liye
def get_tables(db_name):
    conn = get_connection(db_name)
    cursor = conn.cursor()
    cursor.execute("SHOW TABLES")
    tables = [row[0] for row in cursor.fetchall()]
    cursor.close()
    conn.close()
    return tables

# 3. Selected database ka schema nikalne ke liye (LLM ke context ke liye)
def get_schema(db_name):
    conn = get_connection(db_name)
    cursor = conn.cursor()
    cursor.execute("SHOW TABLES")
    tables = [row[0] for row in cursor.fetchall()]
    
    schema_text = ""
    for table in tables:
        cursor.execute(f"DESCRIBE `{table}`")
        cols = [f"{col[0]} ({col[1]})" for col in cursor.fetchall()]
        schema_text += f"Table `{table}`: {', '.join(cols)}\n"
    
    cursor.close()
    conn.close()
    return schema_text

# 4. Smart SQL Generator (Irrelevant questions handle karne ke saath)
def generate_sql(question, db_name, is_admin=False):
    schema = get_schema(db_name) if db_name else "No database selected."

    if is_admin:
        permission_rule = "User ADMIN hai. Tum koi bhi valid MySQL query bana sakte ho: SELECT, INSERT, UPDATE, DELETE, ALTER, CREATE DATABASE, DROP, etc."
    else:
        permission_rule = "User NORMAL hai. Sirf SELECT query banao. Agar user DELETE, UPDATE, INSERT, DROP ya CREATE karne ko bole, toh SQL mat banao aur type 'chat' me bolo: 'Yeh action sirf Admin kar sakta hai. Pehle Admin login karein.'"

    system_prompt = f"""
    Tum ek MySQL expert assistant ho. Currently selected database '{db_name}' hai.
    Schema:
    {schema}

    Rules:
    1. {permission_rule}
    2. Agar sawal database se relevant NAHI hai, toh type 'chat' me polite jawab do.
    3. Hamesha strict JSON format me reply karo:
       - SQL ke liye: {{"type": "sql", "content": "QUERY HERE"}}
       - Chat ke liye: {{"type": "chat", "content": "Reply here"}}
    4. IMPORTANT: Chat reply hamesha sirf English ya Hinglish (Roman letters) me hi do. Kabhi bhi Hindi (Devanagari script) use mat karo.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        response_format={"type": "json_object"},
        temperature=0
    )
    return json.loads(response.choices[0].message.content)


def run_query(sql, db_name, is_admin=False):
    # Extra safety check agar normal user SQL injection/modify try kare
    if not is_admin and not sql.strip().upper().startswith(("SELECT", "SHOW", "DESCRIBE")):
        raise PermissionError("You can't access: Modify/Delete sirf Admin kar sakta hai.")

    conn = get_connection(db_name if db_name else None)
    cursor = conn.cursor()
    cursor.execute(sql)

    # Agar SELECT jaisi query hai jo rows return karti hai
    if cursor.description:
        cols = [desc[0] for desc in cursor.description]
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        return cols, rows, None
    else:
        # Agar INSERT / UPDATE / DELETE / CREATE / DROP hai
        conn.commit()
        affected = cursor.rowcount
        cursor.close()
        conn.close()
        return [], [], f"Admin query executed successfully! ({affected} row(s) affected)"