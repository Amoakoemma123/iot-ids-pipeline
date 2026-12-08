# CICFlowMeter 4.0 (UNB source in ../../../CICFlowMeter-master, copied in at build time) on Java 8 with libpcap.
FROM eclipse-temurin:8-jdk-focal
RUN sed -i "s|http://|https://|g" /etc/apt/sources.list && apt-get update && apt-get install -y --no-install-recommends libpcap0.8 libpcap-dev maven unzip && rm -rf /var/lib/apt/lists/*
COPY CICFlowMeter /opt/cfm
WORKDIR /opt/cfm
RUN cd jnetpcap/linux/jnetpcap-1.4.r1425 && mvn -q install:install-file -Dfile=jnetpcap.jar -DgroupId=org.jnetpcap \
      -DartifactId=jnetpcap -Dversion=1.4.1 -Dpackaging=jar && cd /opt/cfm && chmod +x gradlew && ./gradlew --no-daemon distZip \
      && mkdir -p /opt/dist && cd /opt/dist && jar xf /opt/cfm/build/distributions/*.zip
ENV TZ=UTC LD_LIBRARY_PATH=/opt/cfm/jnetpcap/linux/jnetpcap-1.4.r1425
# usage: docker run --rm -v <in>:/in -v <out>:/out cfm  (all pcaps of /in -> CSVs in /out)
ENTRYPOINT ["/bin/sh", "-c", "java -Djava.library.path=$LD_LIBRARY_PATH -cp '/opt/dist/CICFlowMeter-4.0/lib/*' cic.cs.unb.ca.ifm.Cmd /in /out"]
