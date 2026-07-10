SELECT 'CREATE DATABASE langflow OWNER app'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'langflow')\gexec
